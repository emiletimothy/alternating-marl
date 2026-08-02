"""
Generate all figures for the LBF benchmark comparison.

Figures produced (into --out_dir):
  1. return_vs_steps.png       — mean ± std team return vs env steps, per algo
  2. completion_vs_steps.png   — mean ± std completion rate vs env steps
  3. auc_bar.png               — AUC comparison across algos
  4. steps_to_threshold.png    — steps to hit 50% / 80% of best final return
  5. wallclock_bar.png         — wall-clock training time per algo
  6. seed_variability.png      — final performance IQM ± 95% bootstrap CI
  7. alt_stability.png         — alternating |Δθ|, KL, TRPO accept rate over
                                  outer iterations (alternating only)
  8. return_vs_k.png           — final return of alternating vs k (with baseline
                                  bands drawn as reference)
  9. comm_vs_k.png             — communication cost (bits/step) vs k
  10. summary_table.csv        — aggregate metrics table

Consumes the pickle produced by `aggregate.py`.
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 150,
    "axes.grid": True, "grid.alpha": 0.3,
    "font.size": 11,
})

BASELINE_TAGS = ("ippo", "mappo", "qmix")
ALT_TAGS = ("alternating",)


def _color_for(tag: str, k=None):
    palette = {"ippo": "#1f77b4", "mappo": "#ff7f0e",
               "qmix": "#2ca02c", "alternating": "#d62728"}
    return palette.get(tag, "#7f7f7f")


def _label_for(tag: str, k=None):
    if tag == "alternating":
        return f"Alternating (k={k})"
    return tag.upper()


def plot_return_curves(agg, out_path, key="ret"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (tag, k), v in agg.items():
        grid = v["grid"]
        mean = v[f"{key}_mean"]; std = v[f"{key}_std"]
        c = _color_for(tag, k)
        ls = "-" if tag == "alternating" else "--"
        ax.plot(grid, mean, color=c, ls=ls, lw=2, label=_label_for(tag, k))
        ax.fill_between(grid, mean - std, mean + std, color=c, alpha=0.15)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Team return" if key == "ret" else "Task completion rate")
    ax.set_title(f"{'Team return' if key == 'ret' else 'Completion rate'} vs env steps")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_auc_bar(agg, out_path):
    keys = list(agg.keys())
    labels = [_label_for(t, k) for (t, k) in keys]
    vals = [agg[key]["auc"] for key in keys]
    colors = [_color_for(t, k) for (t, k) in keys]
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(labels)), 4.5))
    ax.bar(range(len(labels)), vals, color=colors)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylabel("Normalised AUC of learning curve")
    ax.set_title("Area under learning curve")
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_steps_to_threshold(agg, out_path):
    finals = [v["final_mean"] for v in agg.values()]
    if not finals: return
    best = max(finals)
    thresholds = {"50%": 0.5 * best, "80%": 0.8 * best}
    from aggregate import steps_to_threshold
    fig, ax = plt.subplots(figsize=(8, 4.5))
    keys = list(agg.keys())
    labels = [_label_for(t, k) for (t, k) in keys]
    x = np.arange(len(labels))
    w = 0.35
    for i, (name, thr) in enumerate(thresholds.items()):
        stt = steps_to_threshold(agg, thr)
        vals = [stt[key] for key in keys]
        # replace inf with a sentinel bar at max grid
        max_g = max(v["grid"][-1] for v in agg.values())
        vals_plot = [v if np.isfinite(v) else max_g * 1.05 for v in vals]
        ax.bar(x + (i - 0.5) * w, vals_plot, width=w,
               label=f"{name} of best ({thr:.2f})")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylabel("Env steps to reach threshold")
    ax.set_title("Steps-to-threshold")
    ax.legend()
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_wallclock(agg, out_path):
    keys = list(agg.keys())
    labels = [_label_for(t, k) for (t, k) in keys]
    vals = [agg[key]["wall_mean"] for key in keys]
    errs = [agg[key]["wall_std"] for key in keys]
    colors = [_color_for(t, k) for (t, k) in keys]
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(labels)), 4.5))
    ax.bar(range(len(labels)), vals, yerr=errs, color=colors, capsize=3)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylabel("Wall-clock training time (s)")
    ax.set_title("Wall-clock training time")
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_seed_variability(agg, out_path):
    keys = list(agg.keys())
    labels = [_label_for(t, k) for (t, k) in keys]
    iqms = [agg[key]["final_iqm"] for key in keys]
    lows = [agg[key]["final_ci"][0] for key in keys]
    highs = [agg[key]["final_ci"][1] for key in keys]
    colors = [_color_for(t, k) for (t, k) in keys]
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(labels)), 4.5))
    x = np.arange(len(labels))
    lower = [i - lo for i, lo in zip(iqms, lows)]
    upper = [hi - i for i, hi in zip(iqms, highs)]
    ax.errorbar(x, iqms, yerr=[lower, upper], fmt="o", color="black",
                ecolor="gray", capsize=4, ms=8)
    for xi, ci, c in zip(x, iqms, colors):
        ax.scatter([xi], [ci], color=c, zorder=3, s=80)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylabel("Final team return (IQM ± 95% CI)")
    ax.set_title("Seed variability (last-20% mean of curve)")
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_alt_stability(agg, out_path):
    alt_items = [((t, k), v) for (t, k), v in agg.items() if t == "alternating"]
    if not alt_items: return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for (t, k), v in alt_items:
        c = _color_for(t, k); label = _label_for(t, k)
        # Values are single scalars per group in aggregate; use as bar height.
        pass
    # Aggregate as simple bar chart.
    labels = [f"k={k}" for (_, k), _ in alt_items]
    kls = [v["stab_kl_mean"] for _, v in alt_items]
    deltas = [v["stab_delta_median"] for _, v in alt_items]
    accepted = [v["accepted_frac_mean"] or 0 for _, v in alt_items]
    x = np.arange(len(labels))
    axes[0].bar(x, kls, color="#d62728"); axes[0].set_title("Mean |KL| per outer iter")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels)
    axes[1].bar(x, deltas, color="#d62728"); axes[1].set_title("Median |Δθ| per outer iter")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
    axes[2].bar(x, accepted, color="#d62728"); axes[2].set_title("TRPO line-search accept rate")
    axes[2].set_xticks(x); axes[2].set_xticklabels(labels); axes[2].set_ylim(0, 1.05)
    fig.suptitle("Alternating-update stability")
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_return_vs_k(agg, out_path):
    """Plot final team return vs k for every algorithm (all four are
    now under the same k-observability constraint)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for tag in ("alternating",) + BASELINE_TAGS:
        items = sorted([((t, k), v) for (t, k), v in agg.items()
                        if t == tag and k is not None],
                       key=lambda kv: kv[0][1])
        if not items: continue
        ks = [k for (_, k), _ in items]
        finals = [v["final_mean"] for _, v in items]
        stds = [v["final_std"] for _, v in items]
        ls = "-" if tag == "alternating" else "--"
        ax.errorbar(ks, finals, yerr=stds, marker="o", lw=2, ls=ls,
                    color=_color_for(tag), label=tag.upper() if tag != "alternating" else "Alternating")
    ax.set_xlabel("k (matched observability budget)")
    ax.set_ylabel("Final team return")
    ax.set_title("Performance vs k under matched observability")
    ax.legend(); fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_comm_vs_k(agg, out_path):
    """Coordinator-level communication cost (bits/step) as k varies.

    Alternating: dispatcher observes k agents  →  scales as k.
    MAPPO/QMIX: centralised component observes all n agents  →  flat.
    IPPO: no centralised component  →  0.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for tag in ("alternating",) + BASELINE_TAGS:
        items = sorted([((t, k), v) for (t, k), v in agg.items()
                        if t == tag and k is not None],
                       key=lambda kv: kv[0][1])
        if not items: continue
        ks = [k for (_, k), _ in items]
        bits = [v["comm_bits_per_step"] for _, v in items]
        ls = "-" if tag == "alternating" else "--"
        ax.plot(ks, bits, "o", lw=2, ls=ls, color=_color_for(tag),
                label=tag.upper() if tag != "alternating" else "Alternating (dispatcher)")
    ax.set_xlabel("k (matched per-agent observability budget)")
    ax.set_ylabel("Coordinator comm cost (bits / env step)")
    ax.set_title("Coordinator communication cost vs k")
    ax.legend(); fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def write_summary_csv(agg, out_path):
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "k", "n_seeds", "final_mean", "final_std", "final_iqm",
                    "auc", "wall_mean_s", "n_params", "comm_bits_per_step",
                    "stab_kl_mean", "stab_delta_median", "accepted_frac"])
        for (tag, k), v in agg.items():
            w.writerow([tag, k, v["n_seeds"],
                        f"{v['final_mean']:.4f}", f"{v['final_std']:.4f}",
                        f"{v['final_iqm']:.4f}", f"{v['auc']:.4f}",
                        f"{v['wall_mean']:.1f}", v["n_params_total"],
                        v["comm_bits_per_step"],
                        f"{v['stab_kl_mean']:.4f}",
                        f"{v['stab_delta_median']:.4f}",
                        f"{v['accepted_frac_mean']:.3f}" if v["accepted_frac_mean"] is not None else ""])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agg", default="./results/aggregated.pkl")
    p.add_argument("--out_dir", default="./results/figures")
    args = p.parse_args()

    with open(args.agg, "rb") as f:
        agg = pickle.load(f)
    os.makedirs(args.out_dir, exist_ok=True)

    plot_return_curves(agg, os.path.join(args.out_dir, "return_vs_steps.png"), key="ret")
    plot_return_curves(agg, os.path.join(args.out_dir, "completion_vs_steps.png"), key="comp")
    plot_auc_bar(agg, os.path.join(args.out_dir, "auc_bar.png"))
    plot_steps_to_threshold(agg, os.path.join(args.out_dir, "steps_to_threshold.png"))
    plot_wallclock(agg, os.path.join(args.out_dir, "wallclock_bar.png"))
    plot_seed_variability(agg, os.path.join(args.out_dir, "seed_variability.png"))
    plot_alt_stability(agg, os.path.join(args.out_dir, "alt_stability.png"))
    plot_return_vs_k(agg, os.path.join(args.out_dir, "return_vs_k.png"))
    plot_comm_vs_k(agg, os.path.join(args.out_dir, "comm_vs_k.png"))
    write_summary_csv(agg, os.path.join(args.out_dir, "summary_table.csv"))
    print(f"Wrote figures + summary_table.csv to {args.out_dir}")


if __name__ == "__main__":
    main()
