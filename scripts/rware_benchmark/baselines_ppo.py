"""IPPO / MAPPO baselines on RWARE with matched capacity and env-step budget."""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines_common import (
    RWAREEnv, MLPPolicy, MLPValue, n_params, comm_bits,
    eval_baseline, make_log_stub, dump_log,
)


@dataclass
class PPOConfig:
    env_id: str = "rware-small-16ag-v2"
    k: int = 4
    total_env_steps: int = 500_000
    rollout_len: int = 4096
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
    eval_episodes: int = 5
    eval_horizon: int = 500
    log_dir: str = "./results_rware/baselines"
    tag: str = "ippo"
    centralised_critic: bool = False


def _param_norm(module):
    with torch.no_grad():
        return float(torch.sqrt(sum((p ** 2).sum() for p in module.parameters())).item())


def train_ppo(cfg: PPOConfig):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    env = RWAREEnv(cfg.env_id, seed=cfg.seed, k=cfg.k)
    actor = MLPPolicy(env.obs_dim, env.n_actions, cfg.hidden)
    critic_in = env.obs_dim * env.n_players if cfg.centralised_critic else env.obs_dim
    critic = MLPValue(critic_in, cfg.hidden)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=cfg.lr)

    def make_critic_input(obs_stack):
        if not cfg.centralised_critic:
            return obs_stack
        flat = obs_stack.reshape(-1)
        return np.tile(flat, (env.n_players, 1))

    def act_stochastic(obs_stack):
        with torch.no_grad():
            logits = actor(torch.from_numpy(obs_stack))
            return torch.distributions.Categorical(logits=logits).sample().numpy()

    coord_comm = (env.n_players if cfg.centralised_critic else 0) * int(
        np.ceil(np.log2(max(env.grid_h * env.grid_w, 2))))
    log = make_log_stub(asdict(cfg), {
        "n_params_actor": n_params(actor),
        "n_params_critic": n_params(critic),
        "comm_bits_per_step": coord_comm,
    })
    log_path = f"{cfg.log_dir}/{cfg.tag}_k{cfg.k}_seed{cfg.seed}.json"

    steps_done = 0; t_start = time.time()
    last_eval_step = -cfg.eval_every_steps
    prev_actor_norm = _param_norm(actor)
    obs = env.reset(seed=cfg.seed)

    while steps_done < cfg.total_env_steps:
        obs_buf = np.zeros((cfg.rollout_len, env.n_players, env.obs_dim), dtype=np.float32)
        cobs_buf = np.zeros((cfg.rollout_len, env.n_players, critic_in), dtype=np.float32)
        act_buf = np.zeros((cfg.rollout_len, env.n_players), dtype=np.int64)
        rew_buf = np.zeros((cfg.rollout_len,), dtype=np.float32)
        done_buf = np.zeros((cfg.rollout_len,), dtype=np.float32)
        val_buf = np.zeros((cfg.rollout_len, env.n_players), dtype=np.float32)
        logp_buf = np.zeros((cfg.rollout_len, env.n_players), dtype=np.float32)

        T_actual = cfg.rollout_len
        for t in range(cfg.rollout_len):
            with torch.no_grad():
                obs_t = torch.from_numpy(obs)
                logits = actor(obs_t)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample(); logp = dist.log_prob(a)
                cobs_np = make_critic_input(obs)
                v = critic(torch.from_numpy(cobs_np))
            actions = a.numpy()
            n_obs, r, done, _info = env.step(actions)
            obs_buf[t] = obs; cobs_buf[t] = cobs_np
            act_buf[t] = actions; rew_buf[t] = r; done_buf[t] = float(done)
            val_buf[t] = v.numpy(); logp_buf[t] = logp.numpy()
            obs = n_obs
            steps_done += 1
            if done: obs = env.reset()
            if steps_done >= cfg.total_env_steps:
                T_actual = t + 1; break

        T = T_actual
        obs_buf = obs_buf[:T]; cobs_buf = cobs_buf[:T]; act_buf = act_buf[:T]
        rew_buf = rew_buf[:T]; done_buf = done_buf[:T]; val_buf = val_buf[:T]; logp_buf = logp_buf[:T]

        with torch.no_grad():
            last_v = critic(torch.from_numpy(make_critic_input(obs))).numpy()

        adv = np.zeros((T, env.n_players), dtype=np.float32)
        ret = np.zeros((T, env.n_players), dtype=np.float32)
        gae = np.zeros(env.n_players, dtype=np.float32)
        for t in reversed(range(T)):
            next_v = last_v if t == T - 1 else val_buf[t + 1]
            nonterm = 1.0 - done_buf[t]
            delta = rew_buf[t] + cfg.gamma * next_v * nonterm - val_buf[t]
            gae = delta + cfg.gamma * cfg.lam * nonterm * gae
            adv[t] = gae; ret[t] = gae + val_buf[t]

        flat_obs = torch.from_numpy(obs_buf.reshape(-1, env.obs_dim))
        flat_cobs = torch.from_numpy(cobs_buf.reshape(-1, critic_in))
        flat_act = torch.from_numpy(act_buf.reshape(-1))
        flat_adv = torch.from_numpy(adv.reshape(-1))
        flat_ret = torch.from_numpy(ret.reshape(-1))
        flat_logp_old = torch.from_numpy(logp_buf.reshape(-1))
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
        N = flat_obs.shape[0]

        total_pol, total_v, kls = 0.0, 0.0, []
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
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
                opt.step()
                total_pol += float(pol_loss.item()); total_v += float(v_loss.item())
                kls.append(float((flat_logp_old[idx] - logp).mean().item()))

        cur = _param_norm(actor)
        log["stability"].append({
            "steps": steps_done,
            "kl": float(np.mean(kls)) if kls else 0.0,
            "policy_delta": abs(cur - prev_actor_norm),
        })
        prev_actor_norm = cur

        if steps_done - last_eval_step >= cfg.eval_every_steps:
            r_mean, d_mean = eval_baseline(env, act_stochastic,
                                           cfg.eval_episodes, cfg.eval_horizon,
                                           seed=cfg.seed * 1000 + steps_done)
            wall = time.time() - t_start
            log["eval"].append({
                "step": steps_done, "team_return": r_mean,
                "completion_rate": d_mean, "wall_time": wall,
            })
            print(f"[{cfg.tag}-rware k={cfg.k} seed={cfg.seed}] "
                  f"steps={steps_done}/{cfg.total_env_steps} "
                  f"return={r_mean:.2f} deliveries={d_mean:.2f} wall={wall:.1f}s")
            last_eval_step = steps_done
            dump_log(log_path, log)

    log["total_wall_time"] = time.time() - t_start
    dump_log(log_path, log)
    return log_path


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ippo", "mappo"], default="ippo")
    p.add_argument("--env_id", default="rware-small-16ag-v2")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--total_env_steps", type=int, default=500_000)
    p.add_argument("--rollout_len", type=int, default=4096)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval_every_steps", type=int, default=20_000)
    p.add_argument("--eval_episodes", type=int, default=5)
    p.add_argument("--eval_horizon", type=int, default=500)
    p.add_argument("--log_dir", default="./results_rware/baselines")
    args = p.parse_args()
    cfg = PPOConfig(
        env_id=args.env_id, k=args.k, total_env_steps=args.total_env_steps,
        rollout_len=args.rollout_len, hidden=args.hidden, seed=args.seed,
        eval_every_steps=args.eval_every_steps, eval_episodes=args.eval_episodes,
        eval_horizon=args.eval_horizon,
        log_dir=args.log_dir, tag=args.algo,
        centralised_critic=(args.algo == "mappo"),
    )
    train_ppo(cfg)
