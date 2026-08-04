"""QMIX baseline on RWARE with matched capacity and env-step budget."""
from __future__ import annotations

import time
import random
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines_common import (
    RWAREEnv, n_params, eval_baseline, make_log_stub, dump_log,
)


class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )
    def forward(self, x): return self.net(x)


class QMixer(nn.Module):
    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 32,
                 hyper_hidden: int = 64):
        super().__init__()
        self.n_agents = n_agents; self.embed_dim = embed_dim
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, hyper_hidden), nn.ReLU(),
            nn.Linear(hyper_hidden, n_agents * embed_dim))
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, hyper_hidden), nn.ReLU(),
            nn.Linear(hyper_hidden, embed_dim))
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim), nn.ReLU(),
            nn.Linear(embed_dim, 1))

    def forward(self, agent_qs, state):
        B = agent_qs.shape[0]
        w1 = torch.abs(self.hyper_w1(state)).view(B, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(state).view(B, 1, self.embed_dim)
        w2 = torch.abs(self.hyper_w2(state)).view(B, self.embed_dim, 1)
        b2 = self.hyper_b2(state).view(B, 1, 1)
        hidden = F.elu(torch.bmm(agent_qs.unsqueeze(1), w1) + b1)
        out = torch.bmm(hidden, w2) + b2
        return out.view(B)


class ReplayBuffer:
    def __init__(self, capacity, n_agents, obs_dim):
        self.capacity = capacity; self.n_agents = n_agents; self.obs_dim = obs_dim
        self.pos = 0; self.size = 0
        self.obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, n_agents), dtype=np.int64)
        self.rew = np.zeros((capacity,), dtype=np.float32)
        self.done = np.zeros((capacity,), dtype=np.float32)
    def add(self, o, a, r, no, d):
        i = self.pos
        self.obs[i] = o; self.next_obs[i] = no
        self.act[i] = a; self.rew[i] = r; self.done[i] = float(d)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    def sample(self, batch):
        idx = np.random.randint(0, self.size, size=batch)
        return (self.obs[idx], self.act[idx], self.rew[idx],
                self.next_obs[idx], self.done[idx])
    def __len__(self): return self.size


@dataclass
class QMIXConfig:
    env_id: str = "rware-small-16ag-v2"
    k: int = 4
    total_env_steps: int = 500_000
    hidden: int = 128
    mixer_embed: int = 32
    gamma: float = 0.99
    lr: float = 5e-4
    batch_size: int = 128
    buffer_capacity: int = 200_000
    warmup_steps: int = 5_000
    train_every_n_steps: int = 4
    target_update_interval: int = 2_000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 100_000
    seed: int = 0
    eval_every_steps: int = 20_000
    eval_episodes: int = 5
    eval_horizon: int = 500
    log_dir: str = "./results_rware/baselines"
    tag: str = "qmix"


def _param_norm(module):
    with torch.no_grad():
        return float(torch.sqrt(sum((p ** 2).sum() for p in module.parameters())).item())


def train_qmix(cfg: QMIXConfig):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed); random.seed(cfg.seed)
    env = RWAREEnv(cfg.env_id, seed=cfg.seed, k=cfg.k)
    state_dim = env.n_players * env.obs_dim
    qnet = QNet(env.obs_dim, env.n_actions, cfg.hidden)
    tgt = QNet(env.obs_dim, env.n_actions, cfg.hidden); tgt.load_state_dict(qnet.state_dict())
    mixer = QMixer(env.n_players, state_dim, embed_dim=cfg.mixer_embed)
    tgt_mixer = QMixer(env.n_players, state_dim, embed_dim=cfg.mixer_embed)
    tgt_mixer.load_state_dict(mixer.state_dict())
    opt = torch.optim.Adam(list(qnet.parameters()) + list(mixer.parameters()), lr=cfg.lr)
    buf = ReplayBuffer(cfg.buffer_capacity, env.n_players, env.obs_dim)

    def eps_at(step):
        frac = min(1.0, step / cfg.eps_decay_steps)
        return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)
    def act_epsgreedy(obs, eps):
        with torch.no_grad():
            q = qnet(torch.from_numpy(obs)).numpy()
        greedy = np.argmax(q, axis=-1)
        rand = np.random.randint(0, env.n_actions, size=env.n_players)
        mask = np.random.random(env.n_players) < eps
        return np.where(mask, rand, greedy)
    def act_deterministic(obs):
        # Eval-time ε-greedy with ε=0.05 (EPyMARL convention). Pure argmax
        # on partially-trained Q-networks frequently degenerates to a fixed
        # no-op and reports spurious zero deliveries.
        with torch.no_grad():
            q = qnet(torch.from_numpy(obs)).numpy()
        greedy = np.argmax(q, axis=-1)
        rand = np.random.randint(0, env.n_actions, size=env.n_players)
        mask = np.random.random(env.n_players) < 0.05
        return np.where(mask, rand, greedy)

    coord_comm = env.n_players * int(np.ceil(np.log2(max(env.grid_h * env.grid_w, 2))))
    log = make_log_stub(asdict(cfg), {
        "n_params_qnet": n_params(qnet),
        "n_params_mixer": n_params(mixer),
        "comm_bits_per_step": coord_comm,
    })
    log_path = f"{cfg.log_dir}/{cfg.tag}_k{cfg.k}_seed{cfg.seed}.json"

    steps_done = 0; t_start = time.time()
    last_eval_step = -cfg.eval_every_steps
    prev_q_norm = _param_norm(qnet)
    obs = env.reset(seed=cfg.seed)

    while steps_done < cfg.total_env_steps:
        eps = eps_at(steps_done)
        a = act_epsgreedy(obs, eps)
        n_obs, r, done, _info = env.step(a)
        buf.add(obs, a, r, n_obs, done)
        obs = n_obs
        steps_done += 1
        if done: obs = env.reset()

        loss_val = 0.0
        if (len(buf) >= max(cfg.batch_size, cfg.warmup_steps)
                and steps_done % cfg.train_every_n_steps == 0):
            b_obs, b_act, b_rew, b_nobs, b_done = buf.sample(cfg.batch_size)
            b_obs_t = torch.from_numpy(b_obs); b_nobs_t = torch.from_numpy(b_nobs)
            b_act_t = torch.from_numpy(b_act).unsqueeze(-1)
            b_rew_t = torch.from_numpy(b_rew); b_done_t = torch.from_numpy(b_done)
            B, n, d = b_obs_t.shape
            q_all = qnet(b_obs_t.view(B * n, d)).view(B, n, env.n_actions)
            q_taken = q_all.gather(-1, b_act_t).squeeze(-1)
            with torch.no_grad():
                q_next_online = qnet(b_nobs_t.view(B * n, d)).view(B, n, env.n_actions)
                a_next = q_next_online.argmax(dim=-1, keepdim=True)
                q_next_tgt = tgt(b_nobs_t.view(B * n, d)).view(B, n, env.n_actions)
                q_next = q_next_tgt.gather(-1, a_next).squeeze(-1)
                state_next = b_nobs_t.reshape(B, -1)
                q_tot_next = tgt_mixer(q_next, state_next)
                target = b_rew_t + cfg.gamma * (1.0 - b_done_t) * q_tot_next
            state = b_obs_t.reshape(B, -1)
            q_tot = mixer(q_taken, state)
            loss = F.mse_loss(q_tot, target)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(list(qnet.parameters()) + list(mixer.parameters()), 10.0)
            opt.step(); loss_val = float(loss.item())
            if steps_done % cfg.target_update_interval == 0:
                tgt.load_state_dict(qnet.state_dict())
                tgt_mixer.load_state_dict(mixer.state_dict())

        if steps_done % 1000 == 0:
            cur = _param_norm(qnet)
            log["stability"].append({
                "steps": steps_done, "eps": eps,
                "loss": loss_val, "policy_delta": abs(cur - prev_q_norm),
            })
            prev_q_norm = cur

        if steps_done - last_eval_step >= cfg.eval_every_steps:
            r_mean, d_mean = eval_baseline(env, act_deterministic,
                                           cfg.eval_episodes, cfg.eval_horizon,
                                           seed=cfg.seed * 1000 + steps_done)
            wall = time.time() - t_start
            log["eval"].append({
                "step": steps_done, "team_return": r_mean,
                "completion_rate": d_mean, "wall_time": wall,
            })
            print(f"[qmix-rware k={cfg.k} seed={cfg.seed}] steps={steps_done}/{cfg.total_env_steps} "
                  f"return={r_mean:.2f} deliveries={d_mean:.2f} eps={eps:.3f} "
                  f"loss={loss_val:.4f} wall={wall:.1f}s")
            last_eval_step = steps_done
            dump_log(log_path, log)

    log["total_wall_time"] = time.time() - t_start
    dump_log(log_path, log)
    return log_path


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--env_id", default="rware-small-16ag-v2")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--total_env_steps", type=int, default=500_000)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval_every_steps", type=int, default=20_000)
    p.add_argument("--eval_episodes", type=int, default=5)
    p.add_argument("--eval_horizon", type=int, default=500)
    p.add_argument("--log_dir", default="./results_rware/baselines")
    args = p.parse_args()
    cfg = QMIXConfig(
        env_id=args.env_id, k=args.k, total_env_steps=args.total_env_steps,
        hidden=args.hidden, seed=args.seed,
        eval_every_steps=args.eval_every_steps, eval_episodes=args.eval_episodes,
        eval_horizon=args.eval_horizon, log_dir=args.log_dir,
    )
    train_qmix(cfg)
