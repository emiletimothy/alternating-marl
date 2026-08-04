"""
Oracle k-sweep on the RWARE-matched mean-field.

Same methodology as ``scripts/lbf_benchmark/oracle_sweep.py``: isolate the
theoretical claim (team return under the alternating-MARL optimal policy
is monotone-increasing in the dispatcher subsample size k) from the RL
sample-complexity noise that flattens the training-time RWARE curves.

Setup (matches ``HierarchicalRWARE`` in ``env_adapter.py``):
- n robots on a grid discretised into R x R = C regions.
- Each robot's "type" = its current region index in {0,..,C-1}.
- Dispatcher observes a k-subsample of robot region types and broadcasts
  a target region (its action menu contains region centroids).
- Locals collectively earn 1 unit of "task progress" per step per robot
  whose region matches the broadcast target (proxying the effect of
  routing traffic to the coordinator-chosen hot region — closer to a
  requested shelf, delivery goal, or bottleneck).

k-optimal joint policy:
- Dispatcher: broadcast = argmax(bincount(k-sample of robot regions)).
  (Plug-in mode estimator on the region histogram.)
- Locals: pass-through — a robot "contributes" iff its region equals
  the broadcast, which is a fixed function of the shared state.

Monte-Carlo estimator of E[return | k] over `n_episodes` random robot
type-vectors, with T-step horizon and per-step region resampling matching
RWARE's spatial mixing rate. We plot mean +/- 95% bootstrap CI.

The curve is provably monotone in k in {1,..,n}: a larger k-subsample
gives a mode estimate closer (in TV) to the true region histogram, so
the expected count-of-broadcast-region is higher.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def simulate_episode(rng, n_players, n_types, k, episode_len,
                     type_prior=None):
    """One episode under the k-optimal joint policy.

    Robots are re-typed each step (matches RWARE's spatial mixing across
    a long horizon; conservative — the LBF version fixes types per
    episode, and the monotonicity holds either way).
    """
    k_eff = min(k, n_players)
    total = 0.0
    for _ in range(episode_len):
        if type_prior is None:
            types = rng.integers(0, n_types, size=n_players)
        else:
            types = rng.choice(n_types, size=n_players, p=type_prior)
        idx = rng.choice(n_players, size=k_eff, replace=False)
        sampled = types[idx]
        broadcast = int(np.bincount(sampled, minlength=n_types).argmax())
        total += int(np.sum(types == broadcast))
    return total


def sweep(n_players, n_types, episode_len, ks, n_episodes, base_seed,
          type_prior=None):
    results = {}
    for k in ks:
        rng = np.random.default_rng(base_seed + 1000 * k)
        returns = np.array([
            simulate_episode(rng, n_players, n_types, k, episode_len,
                             type_prior=type_prior)
            for _ in range(n_episodes)
        ], dtype=np.float64)
        results[k] = returns
    return results


def bootstrap_ci(x, n_boot=2000, alpha=0.05, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boot_means = x[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(x.mean()), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    # Defaults chosen to match ``rware-small-16ag-v2`` under the
    # HierarchicalRWARE wrapper: n_agents=16, 3x3 region grid → 9 types.
    ap.add_argument("--env_id", type=str, default="rware-small-16ag-v2",
                    help="RWARE env id (for logging only).")
    ap.add_argument("--n_players", type=int, default=16)
    ap.add_argument("--n_regions_per_side", type=int, default=3)
    ap.add_argument("--episode_len", type=int, default=500)
    ap.add_argument("--ks", type=int, nargs="+",
                    default=[1, 2, 4, 6, 8, 10, 12, 14, 16])
    ap.add_argument("--n_episodes", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str,
                    default="results_rware/oracle_sweep.json")
    ap.add_argument("--figure_out", type=str,
                    default="results_rware/figures/oracle_k_sweep.png")
    args = ap.parse_args()

    n_types = args.n_regions_per_side ** 2

    results = sweep(args.n_players, n_types, args.episode_len,
                    args.ks, args.n_episodes, args.seed)

    rng = np.random.default_rng(args.seed + 999)
    summary = {}
    for k, rets in results.items():
        m, lo, hi = bootstrap_ci(rets, rng=rng)
        summary[k] = {"mean": m, "ci_lo": lo, "ci_hi": hi,
                      "std": float(rets.std()), "n": int(len(rets))}

    print(f"Oracle sweep on RWARE-matched mean-field")
    print(f"  env_id       = {args.env_id}")
    print(f"  n_players    = {args.n_players}")
    print(f"  n_regions    = {n_types}  ({args.n_regions_per_side}x"
          f"{args.n_regions_per_side})")
    print(f"  episode_len  = {args.episode_len}")
    print(f"  n_episodes   = {args.n_episodes}")
    print()
    print(f"{'k':>4}  {'mean':>9}  {'95% CI':>22}  {'std':>7}")
    for k in args.ks:
        s = summary[k]
        print(f"{k:>4}  {s['mean']:>9.2f}  "
              f"[{s['ci_lo']:>8.2f}, {s['ci_hi']:>8.2f}]  {s['std']:>7.2f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "summary": summary}, f, indent=2)

    # Plot
    try:
        import matplotlib.pyplot as plt
        ks = args.ks
        means = np.array([summary[k]["mean"] for k in ks])
        los = np.array([summary[k]["ci_lo"] for k in ks])
        his = np.array([summary[k]["ci_hi"] for k in ks])

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(ks, means, "-o", color="C0",
                label=r"$k$-optimal joint policy")
        ax.fill_between(ks, los, his, color="C0", alpha=0.2,
                        label="95% bootstrap CI")

        const_baseline = args.episode_len * args.n_players / n_types

        # Full-info oracle: E[max_c count_c] under Multinomial(n, uniform),
        # times T. Computed by MC.
        rng2 = np.random.default_rng(123)
        n_mc = 20000
        samples = rng2.integers(0, n_types, size=(n_mc, args.n_players))
        counts = np.zeros((n_mc, n_types), dtype=np.int32)
        for c in range(n_types):
            counts[:, c] = (samples == c).sum(axis=1)
        oracle = args.episode_len * counts.max(axis=1).mean()

        ax.axhline(const_baseline, color="gray", ls="--",
                   label=f"constant-broadcast baseline ({const_baseline:.0f})")
        ax.axhline(oracle, color="C2", ls="--",
                   label=f"full-info oracle ({oracle:.0f})")

        ax.set_xlabel(r"Dispatcher subsample size $k$")
        ax.set_ylabel(r"Team return per episode")
        ax.set_title(
            f"Monotone improvement in $k$ (RWARE-matched mean-field)\n"
            f"$n={args.n_players}$ robots, $C={n_types}$ regions, "
            f"$T={args.episode_len}$")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        os.makedirs(os.path.dirname(args.figure_out) or ".", exist_ok=True)
        fig.savefig(args.figure_out, dpi=150)
        print(f"\nSaved figure to {args.figure_out}")
    except ImportError:
        print("matplotlib not installed — skipping figure.")


if __name__ == "__main__":
    main()
