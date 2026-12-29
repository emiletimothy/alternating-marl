"""
Env-step-budgeted alternating best-response training on hierarchical LBF.

Budget model
------------
The unit of comparison across algorithms is *underlying LBF env steps*
(one call to `env.step` on the wrapped gymnasium env).

The alternating loop consists of outer iterations. Each outer iteration:

    G-phase : collect ``rollout_len_g`` env steps with π_l fixed (sampled),
              store dispatcher transitions, run PPO update.
    L-phase : collect ``rollout_len_l`` env steps with π_g fixed (sampled),
              store per-agent transitions, run TRPO update.

Total env steps per outer iter = rollout_len_g + rollout_len_l. Training
stops once cumulative env-step count meets the budget.

Every ``eval_every_steps`` env steps we do a small eval rollout and log:
    - team return (raw LBF)
    - task-completion rate (# food collected / total food, averaged over eval)
    - wall-clock time
    - alternating stability signals (KL, |Δπ|, accepted?)

Logs are dumped as JSON for the aggregation script to consume.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import torch

from env_adapter import HierarchicalLBF
from synth_env import SyntheticMFEnv
from agents import DispatcherAgent, LocalAgentTRPO, num_params


def _make_env(cfg):
    """Instantiate the training env. If `env_id` starts with `synmf`,
    build the synthetic mean-field env; otherwise fall back to LBF."""
    if cfg.env_id.startswith("synmf"):
        # Parse "synmf-<n>p-<c>c" e.g. "synmf-8p-4c"
        parts = cfg.env_id.split("-")
        n_players = int(next(p for p in parts if p.endswith("p")).rstrip("p"))
        n_types = int(next(p for p in parts if p.endswith("c")).rstrip("c"))
        return SyntheticMFEnv(n_players=n_players, n_types=n_types,
                              k=cfg.k, seed=cfg.seed)
    return HierarchicalLBF(env_id=cfg.env_id, k=cfg.k,
                           n_regions_per_side=cfg.n_regions_per_side,
                           shaping_alpha=cfg.shaping_alpha, seed=cfg.seed)


@dataclass
class AlternatingConfig:
    env_id: str = "Foraging-15x15-8p-4f-v3"
    k: int = 4
    n_regions_per_side: int = 3
    total_env_steps: int = 500_000
    rollout_len_g: int = 2048
    rollout_len_l: int = 2048
    hidden: int = 128
    gamma: float = 0.99
    lam: float = 0.95
    lr_g: float = 3e-4
    lr_v_l: float = 3e-4
    trpo_max_kl: float = 0.01
    shaping_alpha: float = 0.05
    eval_every_steps: int = 20_000
    eval_episodes: int = 10
    eval_horizon: int = 50
    seed: int = 0
    log_dir: str = "./results/alternating"
    tag: str = "run"


def _param_norm(module):
    with torch.no_grad():
        return float(torch.sqrt(sum((p ** 2).sum() for p in module.parameters())).item())


def evaluate(env: HierarchicalLBF, dispatcher: DispatcherAgent,
             local: LocalAgentTRPO, n_episodes: int, horizon: int, seed: int):
    """Evaluate with sampled actions, as in training.

    Returns (mean_team_return, completion_rate).
    """
    returns, completions = [], []
    total_food = env.n_food
    for e in range(n_episodes):
        s_g, s_l = env.reset(seed=seed + e)
        total = 0.0
        for _ in range(horizon):
            a_g, _ = dispatcher.act(s_g)
            a_l, _ = local.act_vec(s_l)
            s_g, s_l, r_g, _r_l, done, info = env.step(a_g, a_l)
            total += info["team_reward"]
            if done:
                break
        returns.append(total)
        completions.append(1.0 - info["food_remaining"] / total_food)
    return float(np.mean(returns)), float(np.mean(completions))


def train(cfg: AlternatingConfig):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    env = _make_env(cfg)

    dispatcher = DispatcherAgent(env.d_global, env.n_ga, hidden=cfg.hidden,
                                 lr=cfg.lr_g, gamma=cfg.gamma, lam=cfg.lam)
    local = LocalAgentTRPO(env.d_local, env.n_al, hidden=cfg.hidden,
                           v_lr=cfg.lr_v_l, gamma=cfg.gamma, lam=cfg.lam,
                           max_kl=cfg.trpo_max_kl)

    log = {
        "config": asdict(cfg),
        "n_params_dispatcher": num_params(dispatcher.policy, dispatcher.value),
        "n_params_local": num_params(local.policy, local.value),
        "comm_bits_per_step": env.comm_bits_per_step(),
        "eval": [],           # list of dicts: step, team_return, completion, wall
        "stability": [],      # per outer iter: g_kl, l_kl, l_delta, accepted, param norms
    }

    os.makedirs(cfg.log_dir, exist_ok=True)
    log_path = os.path.join(cfg.log_dir,
                            f"{cfg.tag}_k{cfg.k}_seed{cfg.seed}.json")

    steps_done = 0
    t_start = time.time()
    outer_iter = 0
    last_eval_step = -cfg.eval_every_steps
    prev_g_params = _param_norm(dispatcher.policy)
    prev_l_params = _param_norm(local.policy)

    # Reset once; we'll re-reset on episode-done during rollouts.
    s_g, s_l = env.reset(seed=cfg.seed)

    while steps_done < cfg.total_env_steps:
        # Anneal shaping to 0 linearly across training.
        frac_remaining = 1.0 - steps_done / cfg.total_env_steps
        env.set_shaping_weight(frac_remaining)

        # ------------------------------------------------------------------
        # G-phase: collect rollout with π_l fixed (sampled), train PPO.
        # ------------------------------------------------------------------
        g_steps = 0
        while g_steps < cfg.rollout_len_g and steps_done < cfg.total_env_steps:
            a_g, v_g = dispatcher.act(s_g)
            a_l, _ = local.act_vec(s_l)
            n_s_g, n_s_l, r_g, _r_l, done, _info = env.step(a_g, a_l)
            dispatcher.buffer.add(s_g, a_g, r_g, done, v_g)
            s_g, s_l = n_s_g, n_s_l
            g_steps += 1; steps_done += 1
            if done:
                s_g, s_l = env.reset()

        # Bootstrap value
        with torch.no_grad():
            _, last_v = dispatcher.act(s_g)
        g_stats = dispatcher.update(last_value=last_v)

        # ------------------------------------------------------------------
        # L-phase: collect rollout with π_g fixed (sampled), train TRPO.
        # ------------------------------------------------------------------
        l_steps = 0
        # We interleave n_players transitions per env step (shared policy).
        while l_steps < cfg.rollout_len_l and steps_done < cfg.total_env_steps:
            a_g, _ = dispatcher.act(s_g)
            a_l, v_l = local.act_vec(s_l)
            n_s_g, n_s_l, _r_g, r_l, done, _info = env.step(a_g, a_l)
            # Store one transition per agent (shared policy). The reward is
            # the team reward plus that agent's own shaping term.
            # Some envs return one reward for all agents, others one per agent.
            r_l = np.broadcast_to(r_l, (env.n_players,))
            for i in range(env.n_players):
                local.buffer.add(s_l[i], int(a_l[i]), float(r_l[i]), done, float(v_l[i]))
            s_g, s_l = n_s_g, n_s_l
            l_steps += 1; steps_done += 1
            if done:
                s_g, s_l = env.reset()

        _, last_v_arr = local.act_vec(s_l)
        l_stats = local.update(last_values=last_v_arr)

        # ------------------------------------------------------------------
        # Stability tracking.
        # ------------------------------------------------------------------
        cur_g_params = _param_norm(dispatcher.policy)
        cur_l_params = _param_norm(local.policy)
        log["stability"].append({
            "outer_iter": outer_iter,
            "steps": steps_done,
            "g_kl": g_stats["kl"],
            "l_kl": l_stats["kl"],
            "l_delta_norm": l_stats.get("delta_norm", 0.0),
            "l_accepted": bool(l_stats["accepted"]),
            "g_param_delta": abs(cur_g_params - prev_g_params),
            "l_param_delta": abs(cur_l_params - prev_l_params),
        })
        prev_g_params, prev_l_params = cur_g_params, cur_l_params
        outer_iter += 1

        # ------------------------------------------------------------------
        # Eval.
        # ------------------------------------------------------------------
        if steps_done - last_eval_step >= cfg.eval_every_steps:
            r_mean, comp = evaluate(env, dispatcher, local,
                                    cfg.eval_episodes, cfg.eval_horizon,
                                    seed=cfg.seed * 1000 + steps_done)
            wall = time.time() - t_start
            log["eval"].append({
                "step": steps_done,
                "team_return": r_mean,
                "completion_rate": comp,
                "wall_time": wall,
            })
            print(f"[alt k={cfg.k} seed={cfg.seed}] "
                  f"steps={steps_done}/{cfg.total_env_steps}  "
                  f"return={r_mean:.3f}  completion={comp:.2%}  "
                  f"g_kl={g_stats['kl']:.4f} l_kl={l_stats['kl']:.4f}  "
                  f"wall={wall:.1f}s")
            last_eval_step = steps_done
            # Save incrementally.
            with open(log_path, "w") as f:
                json.dump(log, f, indent=2)

    log["total_wall_time"] = time.time() - t_start
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    return log_path


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--env_id", default="Foraging-15x15-8p-4f-v3")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--total_env_steps", type=int, default=500_000)
    p.add_argument("--rollout_len_g", type=int, default=2048)
    p.add_argument("--rollout_len_l", type=int, default=2048)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--trpo_max_kl", type=float, default=0.01)
    p.add_argument("--shaping_alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="alternating")
    p.add_argument("--log_dir", default="./results/alternating")
    p.add_argument("--eval_every_steps", type=int, default=20_000)
    p.add_argument("--eval_episodes", type=int, default=10)
    args = p.parse_args()

    cfg = AlternatingConfig(
        env_id=args.env_id, k=args.k,
        total_env_steps=args.total_env_steps,
        rollout_len_g=args.rollout_len_g, rollout_len_l=args.rollout_len_l,
        hidden=args.hidden, trpo_max_kl=args.trpo_max_kl,
        shaping_alpha=args.shaping_alpha, seed=args.seed, tag=args.tag,
        log_dir=args.log_dir, eval_every_steps=args.eval_every_steps,
        eval_episodes=args.eval_episodes,
    )
    train(cfg)
