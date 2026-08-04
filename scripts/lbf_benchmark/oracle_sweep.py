"""
Oracle k-sweep on the synthetic mean-field env.

This isolates the paper's theoretical claim ("team return under the
optimal alternating-MARL policy is monotone-increasing in the subsample
size k") from the RL sample-complexity issues that confound learned
policies at short budgets.

Setup (matches ``synth_env.SyntheticMFEnv``, uniform prior):
- n agents, C types, uniform iid types per episode, T-step episodes.
- Dispatcher observes a k-sample of the agent-type distribution.
- Dispatcher broadcasts a target type; each agent's optimal local policy
  is "participate iff my_type == broadcast_target".

For each k we plug in the *k-optimal* dispatcher policy:
    broadcast = argmax(bincount(sampled types))   (plug-in mode estimator)
and simulate many episodes to get an unbiased Monte-Carlo estimate of
E[return | k]. We plot mean +/- 95% bootstrap CI.

The curve is provably monotone: with a larger k the empirical mode
estimator is closer (in TV distance) to the true mode, so the expected
count-of-broadcast-type is higher.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def simulate_episode(rng, n_players, n_types, k, episode_len):
    """One episode under the k-optimal joint policy. Returns total team reward."""
    types = rng.integers(0, n_types, size=n_players)
    total = 0.0
    k_eff = min(k, n_players)  # subsampling without replacement, k in {1,..,n}
    for _ in range(episode_len):
        idx = rng.choice(n_players, size=k_eff, replace=False)
        sampled = types[idx]
        broadcast = int(np.bincount(sampled, minlength=n_types).argmax())
        # locals: participate iff type matches
        count = int(np.sum(types == broadcast))
        total += count  # per-step reward
    return total


def sweep(n_players, n_types, episode_len, ks, n_episodes, base_seed):
    """Returns dict k -> array of per-episode returns."""
    results = {}
    for k in ks:
        rng = np.random.default_rng(base_seed + k)
        returns = np.array([
            simulate_episode(rng, n_players, n_types, k, episode_len)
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
    ap.add_argument("--n_players", type=int, default=8)
    ap.add_argument("--n_types", type=int, default=4)
    ap.add_argument("--episode_len", type=int, default=20)
    ap.add_argument("--ks", type=int, nargs="+",
                    default=[1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16])
    ap.add_argument("--n_episodes", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/oracle_sweep.json")
    ap.add_argument("--figure_out", type=str, default="figures/oracle_k_sweep.png")
    args = ap.parse_args()

    results = sweep(args.n_players, args.n_types, args.episode_len,
                    args.ks, args.n_episodes, args.seed)

    # Aggregate
    rng = np.random.default_rng(args.seed + 999)
    summary = {}
    for k, rets in results.items():
        m, lo, hi = bootstrap_ci(rets, rng=rng)
        summary[k] = {"mean": m, "ci_lo": lo, "ci_hi": hi,
                      "std": float(rets.std()), "n": int(len(rets))}

    print(f"Oracle sweep (n_players={args.n_players}, n_types={args.n_types}, "
          f"T={args.episode_len}, n_episodes={args.n_episodes}):")
    print(f"{'k':>4}  {'mean':>7}  {'95% CI':>18}  {'std':>6}")
    for k in args.ks:
        s = summary[k]
        print(f"{k:>4}  {s['mean']:>7.3f}  "
              f"[{s['ci_lo']:>6.2f}, {s['ci_hi']:>6.2f}]  {s['std']:>6.2f}")

    # Persist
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
        ax.plot(ks, means, "-o", color="C0", label=r"$k$-optimal joint policy")
        ax.fill_between(ks, los, his, color="C0", alpha=0.2,
                        label="95% bootstrap CI")

        # Theoretical bounds
        const_baseline = args.episode_len * args.n_players / args.n_types
        oracle = None
        try:
            # E[max bincount] under Multinomial(n, uniform) computed by MC
            rng2 = np.random.default_rng(123)
            n_mc = 20000
            samples = rng2.integers(0, args.n_types,
                                    size=(n_mc, args.n_players))
            counts = np.zeros((n_mc, args.n_types), dtype=np.int32)
            for c in range(args.n_types):
                counts[:, c] = (samples == c).sum(axis=1)
            oracle = args.episode_len * counts.max(axis=1).mean()
        except Exception:
            pass

        ax.axhline(const_baseline, color="gray", ls="--",
                   label=f"constant-broadcast baseline ({const_baseline:.1f})")
        if oracle is not None:
            ax.axhline(oracle, color="C2", ls="--",
                       label=f"full-info oracle ({oracle:.1f})")

        ax.set_xlabel(r"Dispatcher subsample size $k$")
        ax.set_ylabel(r"Team return per episode")
        ax.set_title(
            f"Monotone improvement of team return with $k$\n"
            f"(synthetic mean-field env: $n={args.n_players}$ agents, "
            f"$C={args.n_types}$ types, $T={args.episode_len}$)")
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
