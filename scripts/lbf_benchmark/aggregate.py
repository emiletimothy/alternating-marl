"""
Aggregate all run JSON logs into a single pickle for plotting.

Log discovery
-------------
Recursively scans a directory tree for `*.json` files matching the schema
produced by `alternating.py`, `baselines_ppo.py`, `baselines_qmix.py`.

Grouping
--------
Runs are grouped by (algorithm_tag, k) where:
  - algorithm_tag is inferred from the `config["tag"]` field
  - k is `config["k"]` if present (alternating), else None (baselines)

For each group we collect the per-seed learning curves on a common env-step
grid via linear interpolation.

Metrics
-------
For each (algo, k) group we compute:
  * mean / std return curve on the common grid
  * AUC (trapezoidal) of the mean curve, normalised by total env steps
  * steps-to-threshold at 50% / 80% of the best final return across algos
  * final performance (mean of last 20% of the curve) with 95% CI (bootstrap)
  * IQM of final performance (rliable-style)
  * mean / std wall-clock training time
  * stability summary: median |Δθ| per outer iter, fraction of accepted TRPO
    steps (alternating only), mean KL magnitude
  * communication cost: bits/step (alternating only) or 0 (baselines see all agents)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
from collections import defaultdict

import numpy as np


def _interp_curve(steps, values, grid):
    steps = np.asarray(steps, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if len(steps) < 2:
        return np.full_like(grid, values[0] if len(values) else 0.0, dtype=np.float64)
    return np.interp(grid, steps, values, left=values[0], right=values[-1])


def _bootstrap_ci(x, n_boot: int = 2000, alpha: float = 0.05):
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return 0.0, 0.0
    idx = np.random.randint(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo = np.quantile(means, alpha / 2)
    hi = np.quantile(means, 1 - alpha / 2)
    return float(lo), float(hi)


def _iqm(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    if len(x) == 0: return 0.0
    q1, q3 = np.quantile(x, [0.25, 0.75])
    mask = (x >= q1) & (x <= q3)
    return float(x[mask].mean()) if mask.any() else float(x.mean())


def load_logs(root_dirs):
    files = []
    for d in root_dirs:
        files.extend(glob.glob(os.path.join(d, "**", "*.json"), recursive=True))
    runs = []
    for f in files:
        try:
            with open(f) as fh:
                d = json.load(fh)
        except (json.JSONDecodeError, OSError):
            continue
        if "eval" not in d or "config" not in d:
            continue
        tag = d["config"].get("tag", "unknown")
        k = d["config"].get("k", None)
        seed = d["config"].get("seed", 0)
        runs.append({"path": f, "tag": tag, "k": k, "seed": seed, "log": d})
    return runs


def aggregate(runs, n_grid: int = 100):
    if not runs:
        return {}

    # Establish common env-step grid using the max total_env_steps across runs.
    max_steps = max(r["log"]["config"]["total_env_steps"] for r in runs)
    grid = np.linspace(0, max_steps, n_grid + 1)[1:]  # exclude 0

    # Group by (tag, k)
    groups = defaultdict(list)
    for r in runs:
        groups[(r["tag"], r["k"])].append(r)

    result = {}
    for (tag, k), rs in groups.items():
        curves_ret, curves_comp, wall_totals = [], [], []
        stability_kls, stability_deltas, accepted_fracs = [], [], []
        comm_bits = None
        n_params_total = None
        for r in rs:
            evals = r["log"]["eval"]
            if not evals: continue
            steps = [e["step"] for e in evals]
            rets = [e["team_return"] for e in evals]
            comps = [e["completion_rate"] for e in evals]
            curves_ret.append(_interp_curve(steps, rets, grid))
            curves_comp.append(_interp_curve(steps, comps, grid))
            wall_totals.append(r["log"].get("total_wall_time",
                                            evals[-1]["wall_time"]))
            # Stability
            stab = r["log"].get("stability", [])
            if stab:
                kls = [s.get("kl", s.get("g_kl", 0.0)) for s in stab]
                stability_kls.append(float(np.mean(np.abs(kls))))
                deltas = [s.get("policy_delta",
                                s.get("l_param_delta",
                                      s.get("g_param_delta", 0.0)))
                          for s in stab]
                stability_deltas.append(float(np.median(deltas)))
                if "l_accepted" in stab[0]:
                    accepted_fracs.append(float(np.mean([bool(s["l_accepted"]) for s in stab])))
            # Comm cost + params
            comm_bits = r["log"].get("comm_bits_per_step", 0)
            n_params_total = (r["log"].get("n_params_dispatcher", 0)
                              + r["log"].get("n_params_local", 0)
                              + r["log"].get("n_params_actor", 0)
                              + r["log"].get("n_params_critic", 0)
                              + r["log"].get("n_params_qnet", 0)
                              + r["log"].get("n_params_mixer", 0))

        if not curves_ret:
            continue
        curves_ret = np.stack(curves_ret)  # (n_seeds, n_grid)
        curves_comp = np.stack(curves_comp)

        # Final performance = mean of last 20% of the curve.
        tail = max(1, int(0.2 * curves_ret.shape[1]))
        final_per_seed = curves_ret[:, -tail:].mean(axis=1)
        final_mean = float(final_per_seed.mean())
        final_std = float(final_per_seed.std())
        ci_lo, ci_hi = _bootstrap_ci(final_per_seed)

        # AUC (trapezoid) of mean curve, normalised by total env steps.
        auc = float(np.trapezoid(curves_ret.mean(axis=0), grid) / max_steps)

        result[(tag, k)] = {
            "grid": grid,
            "ret_mean": curves_ret.mean(axis=0),
            "ret_std": curves_ret.std(axis=0),
            "ret_per_seed": curves_ret,
            "comp_mean": curves_comp.mean(axis=0),
            "comp_std": curves_comp.std(axis=0),
            "final_mean": final_mean,
            "final_std": final_std,
            "final_ci": (ci_lo, ci_hi),
            "final_iqm": _iqm(final_per_seed),
            "auc": auc,
            "wall_mean": float(np.mean(wall_totals)) if wall_totals else 0.0,
            "wall_std": float(np.std(wall_totals)) if wall_totals else 0.0,
            "stab_kl_mean": float(np.mean(stability_kls)) if stability_kls else 0.0,
            "stab_delta_median": float(np.mean(stability_deltas)) if stability_deltas else 0.0,
            "accepted_frac_mean": float(np.mean(accepted_fracs)) if accepted_fracs else None,
            "comm_bits_per_step": comm_bits,
            "n_params_total": n_params_total,
            "n_seeds": curves_ret.shape[0],
        }
    return result


def steps_to_threshold(agg: dict, threshold: float):
    """For each (tag, k), find the earliest env-step where the mean curve
    crosses `threshold`. Returns dict of (tag, k) → int steps or np.inf."""
    out = {}
    for key, v in agg.items():
        grid = v["grid"]; curve = v["ret_mean"]
        hits = np.where(curve >= threshold)[0]
        out[key] = float(grid[hits[0]]) if len(hits) else float("inf")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", nargs="+",
                   default=["./results/alternating", "./results/baselines"])
    p.add_argument("--out", default="./results/aggregated.pkl")
    p.add_argument("--n_grid", type=int, default=100)
    args = p.parse_args()

    runs = load_logs(args.dirs)
    print(f"Loaded {len(runs)} runs from {args.dirs}")
    agg = aggregate(runs, n_grid=args.n_grid)
    print(f"Aggregated into {len(agg)} (tag, k) groups")
    for key, v in agg.items():
        print(f"  {key}: seeds={v['n_seeds']}  final={v['final_mean']:.3f}±{v['final_std']:.3f}  "
              f"AUC={v['auc']:.4f}  wall={v['wall_mean']:.1f}s  "
              f"params={v['n_params_total']}  comm={v['comm_bits_per_step']}bits/step")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(agg, f)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
