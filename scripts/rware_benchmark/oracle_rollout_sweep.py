"""
Actual-RWARE k-sweep with a hand-coded k-optimal dispatcher and a
heuristic local controller.

Unlike ``oracle_sweep.py`` (which evaluates the k-optimal policy on the
RWARE-matched synthetic mean-field), this script runs the *real*
``rware`` environment and measures the raw team-delivery reward as a
function of the dispatcher subsample size k.

Design
------
Dispatcher (invoked every ``dispatch_period`` env-steps):
    1. Subsample k robots without replacement (with replacement iff
       k > n_agents; matches the wrapper's convention).
    2. From the k-sample estimate:
         - carry_frac_hat  = mean(carrying)
         - centroid_hat    = mean(pos)
    3. If carry_frac_hat > 0.5: broadcast the closest *workstation*
       (goal cell) to centroid_hat.
       Otherwise:                broadcast the requested-shelf whose
       cell is closest to centroid_hat.
    Larger k ⇒ lower-variance carry_frac / centroid estimate ⇒ better
    target choice ⇒ more deliveries.

Locals (shared heuristic, deterministic given (pos, dir, target)):
    - If carrying a requested shelf: target ← nearest workstation
      (delivery goal). Rware requires you to deliver to a goal cell.
    - If carrying a non-requested shelf: TOGGLE_LOAD to drop.
    - Not carrying and standing on a requested shelf: TOGGLE_LOAD to
      pick up.
    - Otherwise: greedy compass move (turn to face target, then
      FORWARD).
    NB: locals in the "not carrying" case follow the *dispatcher
    broadcast* target (the coordination signal). This is the channel
    through which the dispatcher's k-sample noise flows into team
    return.

Reported metric: sum of raw rware team rewards per episode (= total
deliveries, since rware pays +1 per delivery). We report mean +/- 95 %
bootstrap CI across ``n_episodes`` random seeds per k.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

try:
    import gymnasium as gym
    import rware  # noqa: F401  registers rware-* envs
    from rware.warehouse import Action, Direction
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "rware>=2.0.0 and gymnasium required. pip install rware gymnasium"
    ) from e


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------
def dispatcher_broadcast(base, k, rng):
    """Pick a broadcast target xy from a k-subsample of robots."""
    n = base.n_agents
    pos = np.array([[ag.x, ag.y] for ag in base.agents], dtype=np.float32)
    carry = np.array(
        [1.0 if ag.carrying_shelf is not None else 0.0 for ag in base.agents],
        dtype=np.float32,
    )
    replace = k > n
    idx = rng.choice(n, size=k, replace=replace)
    centroid = pos[idx].mean(axis=0)
    carry_frac = float(carry[idx].mean())

    goals = [(int(gx), int(gy)) for (gx, gy) in base.goals]
    if carry_frac > 0.5:
        candidates = goals
    else:
        # Requested-shelf cells. Fall back to workstations if queue empty.
        candidates = [(int(s.x), int(s.y)) for s in base.request_queue]
        if not candidates:
            candidates = goals

    dists = [abs(cx - centroid[0]) + abs(cy - centroid[1])
             for (cx, cy) in candidates]
    tx, ty = candidates[int(np.argmin(dists))]
    return int(tx), int(ty), carry_frac


# ---------------------------------------------------------------------------
# Local heuristic controller
# ---------------------------------------------------------------------------
_DIR_VEC = {
    Direction.UP: (0, -1),
    Direction.DOWN: (0, 1),
    Direction.LEFT: (-1, 0),
    Direction.RIGHT: (1, 0),
}
# rotation table: rotating LEFT from current → new direction
_LEFT_OF = {
    Direction.UP: Direction.LEFT,
    Direction.LEFT: Direction.DOWN,
    Direction.DOWN: Direction.RIGHT,
    Direction.RIGHT: Direction.UP,
}
_RIGHT_OF = {v: k for k, v in _LEFT_OF.items()}


def _desired_dir(dx, dy):
    """Compass step toward (dx, dy); ties broken to make progress."""
    if abs(dx) >= abs(dy):
        return Direction.RIGHT if dx > 0 else Direction.LEFT
    return Direction.DOWN if dy > 0 else Direction.UP


def _turn_action_toward(cur, tgt):
    if cur == tgt:
        return Action.FORWARD
    # Prefer LEFT if it gets closer in one step; else RIGHT.
    return Action.LEFT if _LEFT_OF[cur] == tgt else Action.RIGHT


def local_action(ag, broadcast_xy, base):
    tx, ty = broadcast_xy
    goals = [(int(gx), int(gy)) for (gx, gy) in base.goals]
    req_ids = {s.id for s in base.request_queue}

    carrying = ag.carrying_shelf
    on_goal = (ag.x, ag.y) in goals

    # If carrying a requested shelf, target the nearest workstation.
    if carrying is not None and carrying.id in req_ids:
        tx, ty = min(goals,
                     key=lambda g: abs(g[0] - ag.x) + abs(g[1] - ag.y))
        if on_goal:
            # Delivered: rware pays on step onto goal while carrying; we
            # can idle here (env resets the shelf demand).
            return int(Action.NOOP.value)

    # If carrying but not a requested shelf: drop it.
    if carrying is not None and carrying.id not in req_ids:
        return int(Action.TOGGLE_LOAD.value)

    # Not carrying: check if standing on a requested shelf → pick up.
    if carrying is None:
        for s in base.shelfs:
            if s.x == ag.x and s.y == ag.y and s.id in req_ids:
                return int(Action.TOGGLE_LOAD.value)

    # Compass move toward (tx, ty).
    dx = tx - ag.x
    dy = ty - ag.y
    if dx == 0 and dy == 0:
        return int(Action.NOOP.value)
    desired = _desired_dir(dx, dy)
    return int(_turn_action_toward(ag.dir, desired).value)


# ---------------------------------------------------------------------------
# Episode rollout
# ---------------------------------------------------------------------------
def _region_of(x, y, gw, gh, R):
    bc = min(int(x * R / max(gw, 1)), R - 1)
    br = min(int(y * R / max(gh, 1)), R - 1)
    return br * R + bc


def run_episode(env, k, rng, dispatch_period=1, n_regions_per_side=3):
    base = env.unwrapped
    gh, gw = base.grid_size
    R = n_regions_per_side
    total_deliv = 0.0
    coord_sum = 0.0  # sum_t #robots in broadcast region
    steps = 0
    broadcast = None
    broadcast_region = None
    obs, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
    while True:
        if broadcast is None or (steps % dispatch_period == 0):
            tx, ty, _ = dispatcher_broadcast(base, k, rng)
            broadcast = (tx, ty)
            broadcast_region = _region_of(tx, ty, gw, gh, R)
        actions = tuple(local_action(ag, broadcast, base) for ag in base.agents)
        obs, rewards, term, trunc, _info = env.step(actions)
        total_deliv += float(np.sum(np.asarray(rewards, dtype=np.float64)))
        # coordination metric: how many robots currently sit in the
        # broadcast target's region
        coord_sum += float(sum(
            1 for ag in base.agents
            if _region_of(ag.x, ag.y, gw, gh, R) == broadcast_region
        ))
        steps += 1
        if term or trunc:
            break
    return coord_sum, total_deliv, steps


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------
def bootstrap_ci(x, n_boot=2000, alpha=0.05, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boot_means = x[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(x.mean()), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env_id", type=str, default="rware-small-16ag-v2")
    ap.add_argument("--ks", type=int, nargs="+",
                    default=[1, 2, 4, 6, 8, 10, 12, 14, 16])
    ap.add_argument("--n_episodes", type=int, default=30,
                    help="Rollout episodes per k.")
    ap.add_argument("--dispatch_period", type=int, default=1,
                    help="Env steps between dispatcher decisions.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str,
                    default="results_rware/oracle_rollout_sweep.json")
    ap.add_argument("--figure_out", type=str,
                    default="results_rware/figures/oracle_rollout_k_sweep.png")
    args = ap.parse_args()

    env = gym.make(args.env_id)
    n_agents = int(env.unwrapped.n_agents)

    print(f"Actual-RWARE oracle rollout sweep")
    print(f"  env_id           = {args.env_id}")
    print(f"  n_agents         = {n_agents}")
    print(f"  n_episodes / k   = {args.n_episodes}")
    print(f"  dispatch_period  = {args.dispatch_period}")
    print()

    results = {}
    print(f"{'k':>4}  {'coord_mean':>10}  {'coord_95%CI':>22}  "
          f"{'deliv_mean':>10}  {'deliv_95%CI':>22}  {'mean_T':>7}")
    for k in args.ks:
        coord = []
        deliv = []
        stepss = []
        for e in range(args.n_episodes):
            rng = np.random.default_rng(args.seed + 100003 * k + e)
            c, d, s = run_episode(env, k, rng,
                                  dispatch_period=args.dispatch_period)
            coord.append(c)
            deliv.append(d)
            stepss.append(s)
        coord = np.array(coord, dtype=np.float64)
        deliv = np.array(deliv, dtype=np.float64)
        rng_c = np.random.default_rng(args.seed + 9 + k)
        rng_d = np.random.default_rng(args.seed + 99 + k)
        cm, clo, chi = bootstrap_ci(coord, rng=rng_c)
        dm, dlo, dhi = bootstrap_ci(deliv, rng=rng_d)
        results[k] = {
            "coord_returns": coord.tolist(),
            "deliv_returns": deliv.tolist(),
            "coord_mean": cm, "coord_ci_lo": clo, "coord_ci_hi": chi,
            "coord_std": float(coord.std()),
            "deliv_mean": dm, "deliv_ci_lo": dlo, "deliv_ci_hi": dhi,
            "deliv_std": float(deliv.std()),
            "mean_steps": float(np.mean(stepss)),
            "n": int(len(coord)),
        }
        print(f"  {k:>3}  {cm:>10.2f}  [{clo:>8.2f}, {chi:>8.2f}]  "
              f"{dm:>10.2f}  [{dlo:>8.2f}, {dhi:>8.2f}]  "
              f"{np.mean(stepss):>7.1f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(
            {"args": vars(args),
             "summary": {k: {kk: vv for kk, vv in v.items()
                             if kk not in ("coord_returns", "deliv_returns")}
                         for k, v in results.items()},
             "coord_returns": {k: v["coord_returns"]
                               for k, v in results.items()},
             "deliv_returns": {k: v["deliv_returns"]
                               for k, v in results.items()}},
            f, indent=2)

    try:
        import matplotlib.pyplot as plt
        ks = args.ks

        def _panel(ax, key, color, ylabel, title_suffix):
            m = np.array([results[k][f"{key}_mean"] for k in ks])
            lo = np.array([results[k][f"{key}_ci_lo"] for k in ks])
            hi = np.array([results[k][f"{key}_ci_hi"] for k in ks])
            ax.plot(ks, m, "-o", color=color,
                    label="k-optimal dispatcher + heuristic locals")
            ax.fill_between(ks, lo, hi, color=color, alpha=0.2,
                            label="95% bootstrap CI")
            ax.set_xlabel(r"Dispatcher subsample size $k$")
            ax.set_ylabel(ylabel)
            ax.set_title(title_suffix)
            ax.legend(loc="lower right", fontsize=8)
            ax.grid(alpha=0.3)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        _panel(axes[0], "coord", "C0",
               r"$\sum_t \#\{\mathrm{robots\ in\ broadcast\ region}\}_t$",
               "Coordination signal quality vs $k$")
        _panel(axes[1], "deliv", "C3",
               "Team deliveries per episode",
               "Raw RWARE deliveries vs $k$")
        fig.suptitle(f"Actual-RWARE rollouts — {args.env_id}, "
                     f"{args.n_episodes} eps/k")
        fig.tight_layout()
        os.makedirs(os.path.dirname(args.figure_out) or ".", exist_ok=True)
        fig.savefig(args.figure_out, dpi=150)
        print(f"\nSaved figure to {args.figure_out}")
    except ImportError:
        print("matplotlib not installed — skipping figure.")


if __name__ == "__main__":
    main()
