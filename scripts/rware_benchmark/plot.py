"""
Generate all figures + markdown tables for the RWARE benchmark.

Figures produced (into --out_dir):
  1. return_vs_steps.png       — team return (mean ± std) vs env steps
  2. deliveries_vs_steps.png   — deliveries/episode vs env steps
  3. auc_bar.png               — normalised AUC per (algo, k)
  4. steps_to_threshold.png    — env steps to reach 50% / 80% of best final
  5. wallclock_bar.png         — wall-clock time per (algo, k)
  6. seed_variability.png      — final return IQM ± 95% bootstrap CI
  7. alt_stability.png         — alternating KL / |Δθ| / TRPO accept rate
  8. return_vs_k.png           — final return vs k for every algorithm
  9. comm_vs_k.png             — coordinator communication cost vs k
 10. unilateral_gaps_vs_k.png  — g_gap, l_gap of alternating BR vs k
 11. error_vs_k_loglog.png     — |return(k=n) - return(k)| vs k (log-log)
 12. summary_table.md          — markdown summary of all metrics
 13. summary_table.csv         — csv equivalent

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
    "axes.grid": True, "grid.alpha": 0.3, "font.size": 11,
})

BASELINE_TAGS = ("ippo", "mappo", "qmix")
ALT_TAG = "alternating"

_PALETTE = {"ippo": "#1f77b4", "mappo": "#ff7f0e",
            "qmix": "#2ca02c", "alternating": "#d62728"}


def _c(tag): return _PALETTE.get(tag, "#7f7f7f")
def _lbl(tag, k):
    return f"Alternating (k={k})" if tag == ALT_TAG else f"{tag.upper()} (k={k})"


def plot_curves(agg, out_path, key="ret", ylab="Team return"):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for (tag, k), v in agg.items():
        grid = v["grid"]
        mean = v[f"{key}_mean"]; std = v[f"{key}_std"]
        ls = "-" if tag == ALT_TAG else "--"
        ax.plot(grid, mean, color=_c(tag), ls=ls, lw=2, label=_lbl(tag, k))
        ax.fill_between(grid, mean - std, mean + std, color=_c(tag), alpha=0.12)
    ax.set_xlabel("Environment steps"); ax.set_ylabel(ylab)
    ax.set_title(f"{ylab} vs env steps")
    ax.legend(loc="best", fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_auc_bar(agg, out_path):
    keys = list(agg.keys())
    labels = [_lbl(t, k) for (t, k) in keys]
    vals = [agg[key]["auc"] for key in keys]
    colors = [_c(t) for (t, _) in keys]
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(labels)), 4.5))
    ax.bar(range(len(labels)), vals, color=colors)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=50, ha="right")
    ax.set_ylabel("Normalised AUC of learning curve"); ax.set_title("Area under learning curve")
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_steps_to_threshold(agg, out_path):
    from aggregate import steps_and_wall_to_threshold
    finals = [v["final_mean"] for v in agg.values()]
    if not finals: return
    best = max(finals)
    thresholds = {"50%": 0.5 * best, "80%": 0.8 * best}
    keys = list(agg.keys()); labels = [_lbl(t, k) for (t, k) in keys]
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(labels)), 5))
    x = np.arange(len(labels)); w = 0.35
    for i, (name, thr) in enumerate(thresholds.items()):
        stw = steps_and_wall_to_threshold(agg, thr)
        vals = [stw[key][0] for key in keys]
        max_g = max(v["grid"][-1] for v in agg.values())
        vals_plot = [v if np.isfinite(v) else max_g * 1.05 for v in vals]
        ax.bar(x + (i - 0.5) * w, vals_plot, width=w, label=f"{name} of best ({thr:.2f})")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=50, ha="right")
    ax.set_ylabel("Env steps to reach threshold"); ax.set_title("Steps-to-threshold")
    ax.legend()
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_wallclock(agg, out_path):
    keys = list(agg.keys()); labels = [_lbl(t, k) for (t, k) in keys]
    vals = [agg[key]["wall_mean"] for key in keys]
    errs = [agg[key]["wall_std"] for key in keys]
    colors = [_c(t) for (t, _) in keys]
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(labels)), 4.5))
    ax.bar(range(len(labels)), vals, yerr=errs, color=colors, capsize=3)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=50, ha="right")
    ax.set_ylabel("Wall-clock training time (s)"); ax.set_title("Wall-clock training time")
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_seed_variability(agg, out_path):
    keys = list(agg.keys()); labels = [_lbl(t, k) for (t, k) in keys]
    iqms = [agg[key]["final_iqm"] for key in keys]
    lows = [agg[key]["final_ci"][0] for key in keys]
    highs = [agg[key]["final_ci"][1] for key in keys]
    colors = [_c(t) for (t, _) in keys]
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(labels)), 4.5))
    x = np.arange(len(labels))
    lower = [i - lo for i, lo in zip(iqms, lows)]
    upper = [hi - i for i, hi in zip(iqms, highs)]
    ax.errorbar(x, iqms, yerr=[lower, upper], fmt="o", color="black",
                ecolor="gray", capsize=4, ms=8)
    for xi, ci, c in zip(x, iqms, colors):
        ax.scatter([xi], [ci], color=c, zorder=3, s=80)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=50, ha="right")
    ax.set_ylabel("Final team return (IQM ± 95% CI)")
    ax.set_title("Seed variability (last-20% mean of learning curve)")
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_alt_stability(agg, out_path):
    items = sorted([((t, k), v) for (t, k), v in agg.items() if t == ALT_TAG],
                   key=lambda kv: kv[0][1])
    if not items: return
    labels = [f"k={k}" for (_, k), _ in items]
    kls = [v["stab_kl_mean"] for _, v in items]
    deltas = [v["stab_delta_median"] for _, v in items]
    accepted = [(v["accepted_frac_mean"] or 0.0) for _, v in items]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    x = np.arange(len(labels))
    axes[0].bar(x, kls, color=_c(ALT_TAG)); axes[0].set_title("Mean |KL| per outer iter")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels)
    axes[1].bar(x, deltas, color=_c(ALT_TAG)); axes[1].set_title("Median |Δθ| per outer iter")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
    axes[2].bar(x, accepted, color=_c(ALT_TAG)); axes[2].set_title("TRPO line-search accept rate")
    axes[2].set_xticks(x); axes[2].set_xticklabels(labels); axes[2].set_ylim(0, 1.05)
    fig.suptitle("Alternating-BR stability on RWARE")
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_return_vs_k(agg, out_path):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for tag in (ALT_TAG,) + BASELINE_TAGS:
        items = sorted([((t, k), v) for (t, k), v in agg.items()
                        if t == tag and k is not None],
                       key=lambda kv: kv[0][1])
        if not items: continue
        ks = [k for (_, k), _ in items]
        finals = [v["final_mean"] for _, v in items]
        stds = [v["final_std"] for _, v in items]
        ls = "-" if tag == ALT_TAG else "--"
        ax.errorbar(ks, finals, yerr=stds, marker="o", lw=2, ls=ls,
                    color=_c(tag), label=tag.upper() if tag != ALT_TAG else "Alternating")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("k (matched coordination-budget)"); ax.set_ylabel("Final team return")
    ax.set_title("Performance vs k under matched coordination budget")
    ax.legend(); fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_comm_vs_k(agg, out_path):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for tag in (ALT_TAG,) + BASELINE_TAGS:
        items = sorted([((t, k), v) for (t, k), v in agg.items()
                        if t == tag and k is not None],
                       key=lambda kv: kv[0][1])
        if not items: continue
        ks = [k for (_, k), _ in items]
        bits = [v["comm_bits_per_step"] for _, v in items]
        ls = "-" if tag == ALT_TAG else "--"
        ax.plot(ks, bits, "o", lw=2, ls=ls, color=_c(tag),
                label=tag.upper() if tag != ALT_TAG else "Alternating (dispatcher)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("k (matched coordination-budget)")
    ax.set_ylabel("Coordinator comm cost (bits / env step)")
    ax.set_title("Coordinator communication cost vs k (RWARE)")
    ax.legend(); fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_unilateral_gaps(agg, out_path):
    items = sorted([((t, k), v) for (t, k), v in agg.items()
                    if t == ALT_TAG and v.get("g_gap_mean") is not None],
                   key=lambda kv: kv[0][1])
    if not items: return
    ks = [k for (_, k), _ in items]
    g_gaps = [v["g_gap_mean"] for _, v in items]
    l_gaps = [v["l_gap_mean"] for _, v in items]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(ks, g_gaps, "o-", lw=2, color="#d62728", label="Dispatcher |gap|")
    ax.plot(ks, l_gaps, "s-", lw=2, color="#9467bd", label="Local |gap|")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("k"); ax.set_ylabel("Mean unilateral-improvement gap (|advantage-shift|)")
    ax.set_title("Alternating-BR Nash diagnostic: unilateral gaps vs k")
    ax.legend(); fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_error_vs_k_loglog(agg, out_path):
    """|return(k=k_max) - return(k)| vs k for every algorithm (log-log)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for tag in (ALT_TAG,) + BASELINE_TAGS:
        items = sorted([((t, k), v) for (t, k), v in agg.items()
                        if t == tag and k is not None],
                       key=lambda kv: kv[0][1])
        if len(items) < 2: continue
        ks = np.array([k for (_, k), _ in items], dtype=float)
        finals = np.array([v["final_mean"] for _, v in items])
        # Baseline: largest k in the sweep — closest we have to full observability.
        k_ref = ks.max()
        ref = finals[ks == k_ref][0]
        errs = np.abs(ref - finals)
        # Drop the k=k_ref point (error is 0 by construction).
        mask = ks < k_ref
        if not mask.any(): continue
        ks_p = ks[mask]; errs_p = errs[mask]
        # Guard against 0 (add small floor).
        errs_p = np.maximum(errs_p, 1e-6)
        ls = "-" if tag == ALT_TAG else "--"
        ax.plot(ks_p, errs_p, "o", lw=2, ls=ls, color=_c(tag),
                label=tag.upper() if tag != ALT_TAG else "Alternating")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("k")
    ax.set_ylabel(r"$|R(k_{\max}) - R(k)|$")
    ax.set_title("Error vs k relative to largest-k reference (log-log)")
    ax.legend(); fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


# ---------------------------------------------------------------------------
# Markdown + CSV tables
# ---------------------------------------------------------------------------
_HEADER = ["algo", "k", "seeds", "final_mean", "final_std", "final_iqm",
           "ci95_lo", "ci95_hi", "auc", "wall_s",
           "comm_bits", "n_params", "kl_mean", "delta_median",
           "accept_frac", "g_gap", "l_gap"]


def _row(tag, k, v):
    return [tag, k, v["n_seeds"],
            f"{v['final_mean']:.4f}", f"{v['final_std']:.4f}",
            f"{v['final_iqm']:.4f}",
            f"{v['final_ci'][0]:.4f}", f"{v['final_ci'][1]:.4f}",
            f"{v['auc']:.4f}", f"{v['wall_mean']:.1f}",
            v["comm_bits_per_step"], v["n_params_total"],
            f"{v['stab_kl_mean']:.4f}", f"{v['stab_delta_median']:.4f}",
            f"{v['accepted_frac_mean']:.3f}" if v["accepted_frac_mean"] is not None else "",
            f"{v['g_gap_mean']:.4f}" if v.get("g_gap_mean") is not None else "",
            f"{v['l_gap_mean']:.4f}" if v.get("l_gap_mean") is not None else ""]


def write_summary_csv(agg, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(_HEADER)
        for (tag, k), v in agg.items():
            w.writerow(_row(tag, k, v))


def write_summary_md(agg, path, threshold_frac=0.5):
    """Two tables:
       (1) headline per-(algo, k) metrics
       (2) time-to-threshold (env steps + wall-clock)."""
    from aggregate import steps_and_wall_to_threshold
    finals = [v["final_mean"] for v in agg.values()]
    if finals:
        threshold = threshold_frac * max(finals)
    else:
        threshold = 0.0
    stw = steps_and_wall_to_threshold(agg, threshold)

    lines = ["# RWARE benchmark summary\n"]
    lines.append(f"Threshold for time-to-return: **{threshold_frac*100:.0f}% of best final "
                 f"return** across all (algo, k) — here **R\\* = {threshold:.3f}**.\n")
    lines.append("## Headline metrics per (algo, k)\n")
    lines.append("| algo | k | seeds | final return (mean ± std) | 95% CI | AUC | wall (s) | comm (bits/step) | params |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for (tag, k), v in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1] if kv[0][1] is not None else -1)):
        lines.append(
            f"| {tag} | {k} | {v['n_seeds']} | "
            f"{v['final_mean']:.3f} ± {v['final_std']:.3f} | "
            f"[{v['final_ci'][0]:.3f}, {v['final_ci'][1]:.3f}] | "
            f"{v['auc']:.3f} | {v['wall_mean']:.1f} | "
            f"{v['comm_bits_per_step']} | {v['n_params_total']} |")
    lines.append("")

    lines.append(f"## Time-to-return ≥ {threshold:.3f}\n")
    lines.append("| algo | k | env steps | wall-clock (s) |")
    lines.append("|---|---|---|---|")
    for (tag, k), (steps, wall) in sorted(stw.items(),
                                           key=lambda kv: (kv[0][0], kv[0][1] if kv[0][1] is not None else -1)):
        steps_s = f"{int(steps):,}" if np.isfinite(steps) else "did not reach"
        wall_s = f"{wall:.1f}" if np.isfinite(wall) else "—"
        lines.append(f"| {tag} | {k} | {steps_s} | {wall_s} |")
    lines.append("")

    # Nash-diagnostic table: unilateral gaps for alternating.
    alt_items = sorted([((t, k), v) for (t, k), v in agg.items()
                        if t == ALT_TAG and v.get("g_gap_mean") is not None],
                       key=lambda kv: kv[0][1])
    if alt_items:
        lines.append("## Unilateral-improvement gaps (alternating-BR only)\n")
        lines.append("Mean |gap| over training iterations. → 0 at Nash of the BR dynamics.\n")
        lines.append("| k | dispatcher |gap| | local |gap| | TRPO accept rate |")
        lines.append("|---|---|---|---|")
        for (_, k), v in alt_items:
            lines.append(f"| {k} | {v['g_gap_mean']:.4f} | {v['l_gap_mean']:.4f} | "
                         f"{(v['accepted_frac_mean'] or 0.0):.3f} |")
        lines.append("")

    with open(path, "w") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agg", default="./results_rware/aggregated.pkl")
    p.add_argument("--out_dir", default="./results_rware/figures")
    args = p.parse_args()
    with open(args.agg, "rb") as f:
        agg = pickle.load(f)
    os.makedirs(args.out_dir, exist_ok=True)

    plot_curves(agg, os.path.join(args.out_dir, "return_vs_steps.png"),
                key="ret", ylab="Team return")
    plot_curves(agg, os.path.join(args.out_dir, "deliveries_vs_steps.png"),
                key="comp", ylab="Deliveries / eval episode")
    plot_auc_bar(agg, os.path.join(args.out_dir, "auc_bar.png"))
    plot_steps_to_threshold(agg, os.path.join(args.out_dir, "steps_to_threshold.png"))
    plot_wallclock(agg, os.path.join(args.out_dir, "wallclock_bar.png"))
    plot_seed_variability(agg, os.path.join(args.out_dir, "seed_variability.png"))
    plot_alt_stability(agg, os.path.join(args.out_dir, "alt_stability.png"))
    plot_return_vs_k(agg, os.path.join(args.out_dir, "return_vs_k.png"))
    plot_comm_vs_k(agg, os.path.join(args.out_dir, "comm_vs_k.png"))
    plot_unilateral_gaps(agg, os.path.join(args.out_dir, "unilateral_gaps_vs_k.png"))
    plot_error_vs_k_loglog(agg, os.path.join(args.out_dir, "error_vs_k_loglog.png"))
    write_summary_csv(agg, os.path.join(args.out_dir, "summary_table.csv"))
    write_summary_md(agg, os.path.join(args.out_dir, "summary_table.md"))
    print(f"Wrote figures + summary_table.{{csv,md}} to {args.out_dir}")


if __name__ == "__main__":
    main()
