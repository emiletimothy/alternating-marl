"""
Alternating-MARL demonstration on LBF: figures + summary using only the
alternating runs (baselines ignored).

Reads results/alternating/*.json and produces into results/figures_alt/:
  - alt_learning_curves.png : team-return curves per k (mean ± std)
  - alt_completion_curves.png : completion-rate curves per k
  - alt_final_vs_k.png : final return vs k with error bars
  - alt_stability.png : mean KL and |Δθ| per outer iter, per k
  - alt_summary.csv : all metrics per (k, seed) and per k
"""
from __future__ import annotations

import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 160,
    "axes.grid": True, "grid.alpha": 0.3,
    "font.size": 11,
})


def load_alt_runs(root="results/alternating"):
    runs = defaultdict(list)
    for f in sorted(glob.glob(f"{root}/*.json")):
        d = json.load(open(f))
        k = d["config"]["k"]
        runs[k].append(d)
    return runs


def _interp(x, y, grid):
    if len(x) < 2:
        return np.full_like(grid, y[0] if len(y) else 0.0, dtype=float)
    return np.interp(grid, x, y, left=y[0], right=y[-1])


def plot_curves(runs, out_path, key="team_return", ylabel="Team return"):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ks = sorted(runs.keys())
    max_steps = max(d["config"]["total_env_steps"] for k in ks for d in runs[k])
    grid = np.linspace(0, max_steps, 101)[1:]
    palette = plt.get_cmap("viridis")(np.linspace(0.15, 0.85, len(ks)))
    for c, k in zip(palette, ks):
        curves = []
        for d in runs[k]:
            steps = [e["step"] for e in d["eval"]]
            vals = [e[key] for e in d["eval"]]
            curves.append(_interp(steps, vals, grid))
        curves = np.stack(curves)
        mean, std = curves.mean(0), curves.std(0)
        ax.plot(grid, mean, color=c, lw=2, label=f"k={k}  (n={len(curves)})")
        ax.fill_between(grid, mean - std, mean + std, color=c, alpha=0.18)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Alternating-MARL on LBF-15x15-8p-4f: {ylabel} vs env steps")
    ax.legend(loc="best")
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_final_vs_k(runs, out_path):
    ks = sorted(runs.keys())
    means, stds, iqms = [], [], []
    for k in ks:
        finals = []
        for d in runs[k]:
            evals = d["eval"]
            # last 20% mean
            tail = max(1, len(evals) // 5)
            finals.append(np.mean([e["team_return"] for e in evals[-tail:]]))
        arr = np.asarray(finals)
        means.append(arr.mean()); stds.append(arr.std())
        # IQM
        sarr = np.sort(arr)
        q1, q3 = np.quantile(sarr, [0.25, 0.75])
        mask = (sarr >= q1) & (sarr <= q3)
        iqms.append(sarr[mask].mean() if mask.any() else arr.mean())

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(ks, means, yerr=stds, marker="o", ms=9, lw=2, capsize=5,
                color="#d62728", label="Mean ± std")
    ax.plot(ks, iqms, "s--", color="black", ms=8, alpha=0.7, label="IQM")
    for k, m in zip(ks, means):
        ax.annotate(f"{m:.3f}", (k, m), textcoords="offset points",
                    xytext=(8, 8), fontsize=10)
    ax.set_xlabel("k (per-agent observability budget)")
    ax.set_ylabel("Final team return (last 20% of curve)")
    ax.set_title("Alternating-MARL: final performance vs k")
    ax.legend(); fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_stability(runs, out_path):
    ks = sorted(runs.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    palette = plt.get_cmap("viridis")(np.linspace(0.15, 0.85, len(ks)))
    for c, k in zip(palette, ks):
        # Concat stability across seeds; take rolling mean.
        for d in runs[k]:
            stab = d.get("stability", [])
            if not stab: continue
            outers = [s["outer_iter"] for s in stab]
            g_kl = [s.get("g_kl", 0.0) for s in stab]
            l_kl = [s.get("l_kl", 0.0) for s in stab]
            l_delta = [s.get("l_param_delta", 0.0) for s in stab]
            axes[0].plot(outers, g_kl, color=c, alpha=0.5, lw=1)
            axes[1].plot(outers, l_kl, color=c, alpha=0.5, lw=1)
            axes[2].plot(outers, l_delta, color=c, alpha=0.5, lw=1)
        # Add legend proxy for this k
        axes[0].plot([], [], color=c, lw=2, label=f"k={k}")
    axes[0].set_title("Dispatcher KL per outer iter"); axes[0].set_xlabel("outer iter"); axes[0].set_ylabel("KL")
    axes[1].set_title("Local policy KL per outer iter"); axes[1].set_xlabel("outer iter"); axes[1].set_ylabel("KL")
    axes[2].set_title("Local |Δθ| per outer iter"); axes[2].set_xlabel("outer iter"); axes[2].set_ylabel("|Δθ|")
    axes[0].legend()
    fig.suptitle("Alternating-MARL training stability")
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def write_summary_csv(runs, out_path):
    rows = []
    for k in sorted(runs.keys()):
        for d in runs[k]:
            evals = d["eval"]
            tail = max(1, len(evals) // 5)
            final_ret = float(np.mean([e["team_return"] for e in evals[-tail:]]))
            final_comp = float(np.mean([e["completion_rate"] for e in evals[-tail:]]))
            rows.append({
                "k": k, "seed": d["config"]["seed"],
                "final_return": final_ret,
                "final_completion": final_comp,
                "wall_min": d.get("total_wall_time", 0) / 60,
                "n_params": d.get("n_params_dispatcher", 0) + d.get("n_params_local", 0),
                "comm_bits_per_step": d.get("comm_bits_per_step", 0),
            })
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def main():
    runs = load_alt_runs()
    print(f"Loaded {sum(len(v) for v in runs.values())} alternating runs across "
          f"k values {sorted(runs.keys())}")
    out_dir = "results/figures_alt"
    os.makedirs(out_dir, exist_ok=True)
    plot_curves(runs, f"{out_dir}/alt_learning_curves.png",
                key="team_return", ylabel="Team return")
    plot_curves(runs, f"{out_dir}/alt_completion_curves.png",
                key="completion_rate", ylabel="Task completion rate")
    plot_final_vs_k(runs, f"{out_dir}/alt_final_vs_k.png")
    plot_stability(runs, f"{out_dir}/alt_stability.png")
    write_summary_csv(runs, f"{out_dir}/alt_summary.csv")
    print(f"Figures + summary written to {out_dir}/")


if __name__ == "__main__":
    main()
