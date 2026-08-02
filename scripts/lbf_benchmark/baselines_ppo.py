"""
IPPO and MAPPO baselines on LBF with matched budget & capacity.

IPPO  : shared-parameter PPO across n_players, per-agent obs, per-agent critic
        that takes only the local obs (fully decentralised training).
MAPPO : shared-parameter PPO actor with a **centralised critic** that takes
        the concatenation of all n_players' local observations.

Both share:
  - 2-layer tanh MLP (hidden 128 by default) matching alternating-MARL.
  - GAE-λ advantage, clipped PPO objective, entropy bonus, gradient clip.
  - Env-step-budgeted training loop (same accounting as alternating.py).
  - Identical log schema for downstream aggregation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines_common import (
    LBFEnv, MLPPolicy, MLPValue, n_params, comm_bits,
    eval_baseline, make_log_stub, dump_log,
)


@dataclass
class PPOConfig:
    env_id: str = "Foraging-15x15-8p-4f-v3"
    k: int = 8   # observability budget: each agent sees (k-1) other teammates
    total_env_steps: int = 500_000
    rollout_len: int = 4096      # env steps per PPO update
    hidden: int = 128
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 3e-4
    clip_eps: float = 0.2
    entropy_coeff: float = 0.01
    value_coeff: float = 0.5
    n_epochs: int = 4
    minibatch_size: int = 512
    seed: int = 0
    eval_every_steps: int = 20_000
    eval_episodes: int = 10
    eval_horizon: int = 50
    log_dir: str = "./results/baselines"
    tag: str = "ippo"
    centralised_critic: bool = False   # False → IPPO, True → MAPPO


def _param_norm(module):
    with torch.no_grad():
        return float(torch.sqrt(sum((p ** 2).sum() for p in module.parameters())).item())


def train_ppo(cfg: PPOConfig):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    env = LBFEnv(cfg.env_id, seed=cfg.seed, k=cfg.k)

    actor = MLPPolicy(env.obs_dim, env.n_actions, cfg.hidden)
    critic_in = env.obs_dim * env.n_players if cfg.centralised_critic else env.obs_dim
    critic = MLPValue(critic_in, cfg.hidden)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=cfg.lr)

    def make_critic_input(obs_stack):
        """obs_stack: (n_players, obs_dim) → (n_players, critic_in) for MAPPO,
        else (n_players, obs_dim) for IPPO."""
        if not cfg.centralised_critic:
            return obs_stack
        flat = obs_stack.reshape(-1)  # (n_players * obs_dim,)
        return np.tile(flat, (env.n_players, 1))  # same global state for every agent

    def act_deterministic(obs_stack):
        with torch.no_grad():
            x = torch.from_numpy(obs_stack)
            logits = actor(x)
            return torch.argmax(logits, dim=-1).numpy()

    # Coordinator-level communication cost (bits/step) — bandwidth consumed
    # by any centralised component. IPPO has no coordinator (0), MAPPO's
    # centralised critic receives all n agents' position summaries.
    if cfg.centralised_critic:
        coord_comm = env.n_players * int(np.ceil(np.log2(env.grid_size ** 2)))
    else:
        coord_comm = 0
    log = make_log_stub(asdict(cfg), {
        "n_params_actor": n_params(actor),
        "n_params_critic": n_params(critic),
        "comm_bits_per_step": coord_comm,
    })
    log_path = f"{cfg.log_dir}/{cfg.tag}_k{cfg.k}_seed{cfg.seed}.json"

    steps_done = 0
    t_start = time.time()
    last_eval_step = -cfg.eval_every_steps
    prev_actor_norm = _param_norm(actor)

    obs = env.reset(seed=cfg.seed)

    # Rollout storage per PPO iteration
    while steps_done < cfg.total_env_steps:
        obs_buf = np.zeros((cfg.rollout_len, env.n_players, env.obs_dim), dtype=np.float32)
        cobs_buf = np.zeros((cfg.rollout_len, env.n_players, critic_in), dtype=np.float32)
        act_buf = np.zeros((cfg.rollout_len, env.n_players), dtype=np.int64)
        rew_buf = np.zeros((cfg.rollout_len,), dtype=np.float32)
        done_buf = np.zeros((cfg.rollout_len,), dtype=np.float32)
        val_buf = np.zeros((cfg.rollout_len, env.n_players), dtype=np.float32)
        logp_buf = np.zeros((cfg.rollout_len, env.n_players), dtype=np.float32)

        for t in range(cfg.rollout_len):
            with torch.no_grad():
                obs_t = torch.from_numpy(obs)
                logits = actor(obs_t)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                logp = dist.log_prob(a)
                cobs_np = make_critic_input(obs)
                cobs_t = torch.from_numpy(cobs_np)
                v = critic(cobs_t)

            actions = a.numpy()
            n_obs, r, done, _info = env.step(actions)
            obs_buf[t] = obs; cobs_buf[t] = cobs_np
            act_buf[t] = actions; rew_buf[t] = r; done_buf[t] = float(done)
            val_buf[t] = v.numpy(); logp_buf[t] = logp.numpy()
            obs = n_obs
            steps_done += 1
            if done:
                obs = env.reset()
            if steps_done >= cfg.total_env_steps:
                # Truncate the rollout in place.
                obs_buf = obs_buf[:t + 1]; cobs_buf = cobs_buf[:t + 1]
                act_buf = act_buf[:t + 1]; rew_buf = rew_buf[:t + 1]
                done_buf = done_buf[:t + 1]; val_buf = val_buf[:t + 1]
                logp_buf = logp_buf[:t + 1]
                break

        T = obs_buf.shape[0]
        # Bootstrap value for last obs
        with torch.no_grad():
            last_v = critic(torch.from_numpy(make_critic_input(obs))).numpy()  # (n_players,)

        # GAE per agent (rewards are shared team reward, values per-agent)
        adv = np.zeros((T, env.n_players), dtype=np.float32)
        ret = np.zeros((T, env.n_players), dtype=np.float32)
        gae = np.zeros(env.n_players, dtype=np.float32)
        for t in reversed(range(T)):
            next_v = last_v if t == T - 1 else val_buf[t + 1]
            nonterm = 1.0 - done_buf[t]
            delta = rew_buf[t] + cfg.gamma * next_v * nonterm - val_buf[t]
            gae = delta + cfg.gamma * cfg.lam * nonterm * gae
            adv[t] = gae
            ret[t] = gae + val_buf[t]

        # Flatten agent dim
        flat_obs = torch.from_numpy(obs_buf.reshape(-1, env.obs_dim))
        flat_cobs = torch.from_numpy(cobs_buf.reshape(-1, critic_in))
        flat_act = torch.from_numpy(act_buf.reshape(-1))
        flat_adv = torch.from_numpy(adv.reshape(-1))
        flat_ret = torch.from_numpy(ret.reshape(-1))
        flat_logp_old = torch.from_numpy(logp_buf.reshape(-1))
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
        N = flat_obs.shape[0]

        total_pol, total_v, total_kl_samples = 0.0, 0.0, []
        for _ in range(cfg.n_epochs):
            perm = torch.randperm(N)
            for start in range(0, N, cfg.minibatch_size):
                idx = perm[start:start + cfg.minibatch_size]
                logits = actor(flat_obs[idx])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(flat_act[idx])
                ratio = torch.exp(logp - flat_logp_old[idx])
                surr1 = ratio * flat_adv[idx]
                surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * flat_adv[idx]
                pol_loss = -torch.min(surr1, surr2).mean()
                v_pred = critic(flat_cobs[idx])
                v_loss = F.mse_loss(v_pred, flat_ret[idx])
                ent = dist.entropy().mean()
                loss = pol_loss + cfg.value_coeff * v_loss - cfg.entropy_coeff * ent
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(
                    list(actor.parameters()) + list(critic.parameters()), 1.0)
                opt.step()
                total_pol += float(pol_loss.item())
                total_v += float(v_loss.item())
                total_kl_samples.append(float((flat_logp_old[idx] - logp).mean().item()))

        cur_actor_norm = _param_norm(actor)
        log["stability"].append({
            "steps": steps_done,
            "kl": float(np.mean(total_kl_samples)) if total_kl_samples else 0.0,
            "policy_delta": abs(cur_actor_norm - prev_actor_norm),
        })
        prev_actor_norm = cur_actor_norm

        if steps_done - last_eval_step >= cfg.eval_every_steps:
            r_mean, comp = eval_baseline(env, act_deterministic,
                                         cfg.eval_episodes, cfg.eval_horizon,
                                         seed=cfg.seed * 1000 + steps_done)
            wall = time.time() - t_start
            log["eval"].append({
                "step": steps_done, "team_return": r_mean,
                "completion_rate": comp, "wall_time": wall,
            })
            print(f"[{cfg.tag} k={cfg.k} seed={cfg.seed}] steps={steps_done}/{cfg.total_env_steps}"
                  f"  return={r_mean:.3f}  completion={comp:.2%}  wall={wall:.1f}s")
            last_eval_step = steps_done
            dump_log(log_path, log)

    log["total_wall_time"] = time.time() - t_start
    dump_log(log_path, log)
    return log_path


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ippo", "mappo"], default="ippo")
    p.add_argument("--env_id", default="Foraging-15x15-8p-4f-v3")
    p.add_argument("--k", type=int, default=8,
                   help="observability budget per agent (each agent sees k-1 others)")
    p.add_argument("--total_env_steps", type=int, default=500_000)
    p.add_argument("--rollout_len", type=int, default=4096)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval_every_steps", type=int, default=20_000)
    p.add_argument("--eval_episodes", type=int, default=10)
    p.add_argument("--log_dir", default="./results/baselines")
    args = p.parse_args()

    cfg = PPOConfig(
        env_id=args.env_id, k=args.k, total_env_steps=args.total_env_steps,
        rollout_len=args.rollout_len, hidden=args.hidden, seed=args.seed,
        eval_every_steps=args.eval_every_steps, eval_episodes=args.eval_episodes,
        log_dir=args.log_dir, tag=args.algo,
        centralised_critic=(args.algo == "mappo"),
    )
    train_ppo(cfg)
