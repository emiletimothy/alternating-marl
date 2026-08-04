"""
Shared utilities for the RWARE baselines (IPPO / MAPPO / QMIX).

Design
------
RWARE per-agent obs is already very local (sensor_range=1, a 3x3 window),
so the k-communication budget in this benchmark controls a **shared
coordination summary** rather than teammate visibility (in LBF every agent
already sees everyone else, so k masks a *subset* of teammates — here we
instead *append* a k-agent region histogram to every agent's obs).

The mask semantics per algorithm are:

- IPPO   : per-agent obs = raw rware obs ++ k-agent region histogram.
- MAPPO  : same actor obs as IPPO; centralised critic obs = raw rware obs ++
           full n-agent region histogram (concatenated to obs for all
           agents). Uses coordinator bandwidth = n · log2(H·W).
- QMIX   : per-agent Q-net obs same as IPPO actor. Global state fed to the
           mixer is the concatenation of all local obs (matching the LBF
           implementation for uniformity).
- Alternating: dispatcher observes only k agents (via HierarchicalRWARE);
           locals observe raw rware obs + dispatcher-broadcast target
           offset (2 dims) + workstation flag + carry flag.

Comm-cost table (bits/env step):
    IPPO                : 0
    Alternating         : k · ceil(log2(H·W))
    MAPPO / QMIX central: n · ceil(log2(H·W))
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn

try:
    import gymnasium as gym
    import rware  # noqa: F401  (registers rware-*)
except ImportError as e:  # pragma: no cover
    raise ImportError("pip install rware gymnasium") from e


# ---------------------------------------------------------------------------
# Matched network primitives.
# ---------------------------------------------------------------------------
class MLPPolicy(nn.Module):
    def __init__(self, in_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )
    def forward(self, x): return self.net(x)


class MLPValue(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
    def forward(self, x): return self.net(x).squeeze(-1)


def n_params(*modules):
    return sum(p.numel() for m in modules for p in m.parameters())


# ---------------------------------------------------------------------------
# RWARE env wrapper with k-agent region-histogram augmentation.
# ---------------------------------------------------------------------------
class RWAREEnv:
    """Stacked-obs RWARE wrapper with a matched k-histogram side-channel.

    The k parameter controls the size of the *coordination summary* that
    every agent's observation is augmented with:

        obs_i  =  raw rware fast_obs_i (d_raw)
               ++ region histogram of k sampled robot positions (R·R)
               ++ region histogram of the current request queue (R·R)

    This provides all four algorithms with an identical per-step
    coordination signal budget, so the k-sweep is a fair
    communication-budget comparison (analogue of the k-masked teammate
    slots used in the LBF benchmark).
    """
    def __init__(self, env_id: str, seed: int = 0,
                 k: int | None = None, n_regions_per_side: int = 3):
        self.env_id = env_id
        self.env = gym.make(env_id)
        base = self.env.unwrapped
        self.n_players = int(base.n_agents)
        gh, gw = base.grid_size
        self.grid_h, self.grid_w = int(gh), int(gw)
        self.d_raw = int(self.env.observation_space[0].shape[0])
        self.n_actions = int(self.env.action_space[0].n)
        self.R = int(n_regions_per_side)
        self.n_regions = self.R * self.R
        self.obs_dim = self.d_raw + 2 * self.n_regions
        self.k = int(k) if k is not None else self.n_players
        self._rng = np.random.default_rng(seed)
        self._last_raw = None

    def _region_hist(self, xs, ys):
        hist = np.zeros(self.n_regions, dtype=np.float32)
        for x, y in zip(xs, ys):
            if x < 0 or y < 0: continue
            bc = min(int(x * self.R / max(self.grid_w, 1)), self.R - 1)
            br = min(int(y * self.R / max(self.grid_h, 1)), self.R - 1)
            hist[br * self.R + bc] += 1.0
        if hist.sum() > 0:
            hist /= hist.sum()
        return hist

    def _summary(self):
        base = self.env.unwrapped
        pos = np.array([[ag.x, ag.y] for ag in base.agents], dtype=np.float32)
        replace = self.k > self.n_players
        idx = self._rng.choice(self.n_players, size=self.k, replace=replace)
        s = pos[idx]
        rob = self._region_hist(s[:, 0], s[:, 1])
        req_xs = np.array([s.x for s in base.request_queue], dtype=np.float32)
        req_ys = np.array([s.y for s in base.request_queue], dtype=np.float32)
        shelf = self._region_hist(req_xs, req_ys)
        return np.concatenate([rob, shelf])

    def _augment(self, raw_stack):
        summary = self._summary()
        n = raw_stack.shape[0]
        aug = np.tile(summary[None, :], (n, 1))
        return np.concatenate([raw_stack, aug], axis=1)

    def reset(self, seed=None):
        s = self._rng.integers(0, 2**31 - 1) if seed is None else int(seed)
        obs, _ = self.env.reset(seed=int(s))
        stacked = np.stack([np.asarray(o, dtype=np.float32) for o in obs])
        self._last_raw = stacked
        return self._augment(stacked)

    def step(self, actions):
        obs, rewards, term, trunc, info = self.env.step(tuple(int(a) for a in actions))
        obs = np.stack([np.asarray(o, dtype=np.float32) for o in obs])
        self._last_raw = obs
        r_team = float(np.sum(np.asarray(rewards, dtype=np.float64)))
        done = bool(term or trunc)
        info = {"team_reward": r_team, "n_deliveries": int(r_team)}
        return self._augment(obs), r_team, done, info


def comm_bits(k: int, grid_h: int, grid_w: int) -> int:
    return int(k * np.ceil(np.log2(max(grid_h * grid_w, 2))))


def eval_baseline(env: RWAREEnv, act_fn, n_episodes: int, horizon: int, seed: int):
    returns, deliveries = [], []
    for e in range(n_episodes):
        obs = env.reset(seed=seed + e)
        total = 0.0
        d = 0
        for _ in range(horizon):
            a = act_fn(obs)
            obs, r, done, _info = env.step(a)
            total += r
            d += int(r)
            if done: break
        returns.append(total)
        deliveries.append(d)
    return float(np.mean(returns)), float(np.mean(deliveries))


def make_log_stub(cfg_dict, extras: dict):
    return {"config": cfg_dict, **extras, "eval": [], "stability": []}


def dump_log(log_path: str, log: dict):
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
