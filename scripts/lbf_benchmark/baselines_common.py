"""
Shared utilities for the LBF baselines (IPPO / MAPPO / QMIX).

Design goals
------------
* Identical network architecture to alternating-MARL: 2-layer tanh MLP
  with configurable hidden width (default 128). Ensures the "matched
  network-capacity" claim is exact.
* Identical env-step accounting: all baselines call `env.step(action_tuple)`
  on the raw gymnasium LBF env; every call counts as one env step and the
  training loop stops at `total_env_steps`.
* Identical log schema to alternating.py so downstream aggregation is
  algorithm-agnostic.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, asdict, field
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import gymnasium as gym
    import lbforaging  # noqa: F401
except ImportError as e:  # pragma: no cover
    raise ImportError("pip install lbforaging gymnasium") from e


# ---------------------------------------------------------------------------
# Network primitives (matched to agents.py)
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
# Observability mask (shared across all algorithms)
# ---------------------------------------------------------------------------
def mask_teammate_obs(obs_stack: np.ndarray, k: int, n_food: int,
                      n_players: int, rng: np.random.Generator) -> np.ndarray:
    """Mask all but (k-1) randomly-chosen other-agent slots to -1.

    LBF per-agent obs layout:
        [food_1(3), ..., food_F(3), self(3), other_1(3), ..., other_{N-1}(3)]

    We resample the visible-teammate subset independently for every agent
    on every call, so k=1 means each agent only sees itself.

    Parameters
    ----------
    obs_stack : (n_players, obs_dim) array from LBFEnv
    k : int in [1, n_players], the per-entity observation budget.
    """
    k = max(1, min(int(k), n_players))
    n_visible_others = k - 1
    if n_visible_others >= n_players - 1:
        return obs_stack  # no masking needed
    masked = obs_stack.copy()
    other_start = 3 * n_food + 3  # skip foods + self
    for i in range(n_players):
        # Choose which of the (n_players - 1) other slots to KEEP.
        keep = rng.choice(n_players - 1, size=n_visible_others, replace=False)
        for j in range(n_players - 1):
            if j in keep:
                continue
            start = other_start + 3 * j
            masked[i, start:start + 3] = -1.0
    return masked


# ---------------------------------------------------------------------------
# Env wrapper — plain LBF (no dispatcher). Provides per-agent obs, optionally
# k-masked so every agent sees only (k-1) other teammates.
# ---------------------------------------------------------------------------
class LBFEnv:
    """Minimal gymnasium LBF wrapper returning per-agent obs stacked.

    Parameters
    ----------
    env_id : str
    seed : int
    k : int | None
        If not None, mask other-agent slots so each agent sees only
        (k-1) randomly-chosen teammates per step. This is the shared
        observability constraint for the fair k-communication comparison.
        None (or k >= n_players) → full observability.
    """
    def __init__(self, env_id: str, seed: int = 0, k: int | None = None):
        self.env_id = env_id
        self.env = gym.make(env_id)
        self.n_players = int(env_id.split("-")[2].rstrip("p"))
        self.n_food = int(env_id.split("-")[3].rstrip("f"))
        self.grid_size = int(env_id.split("-")[1].split("x")[0])
        self.n_actions = 6
        self.obs_dim = 3 * self.n_food + 3 * self.n_players
        self._rng = np.random.default_rng(seed)
        self.k = k if k is not None else self.n_players

    def _apply_mask(self, obs_stack):
        if self.k >= self.n_players:
            return obs_stack
        return mask_teammate_obs(obs_stack, self.k, self.n_food,
                                 self.n_players, self._rng)

    def reset(self, seed=None):
        s = self._rng.integers(0, 2**31 - 1) if seed is None else int(seed)
        obs, _ = self.env.reset(seed=int(s))
        stacked = np.stack([np.asarray(o, dtype=np.float32) for o in obs])
        return self._apply_mask(stacked)

    def step(self, actions):
        obs, rewards, term, trunc, info = self.env.step(tuple(int(a) for a in actions))
        obs = np.stack([np.asarray(o, dtype=np.float32) for o in obs])
        r_team = float(np.sum(rewards))
        done = bool(term or trunc)
        # Count food alive from UNMASKED obs (info only, not seen by agents).
        n_food_alive = 0
        for i in range(self.n_food):
            alive = any(o[3 * i] >= 0 for o in obs)
            if alive: n_food_alive += 1
        info = {"team_reward": r_team, "food_remaining": n_food_alive}
        return self._apply_mask(obs), r_team, done, info


# Communication cost (bits/step) shared across algorithms.
def comm_bits(k: int, grid_size: int) -> int:
    return int(k * np.ceil(np.log2(grid_size ** 2)))


# ---------------------------------------------------------------------------
# Eval loop shared by all baselines.
# ---------------------------------------------------------------------------
def eval_baseline(env: LBFEnv, act_fn: Callable[[np.ndarray], np.ndarray],
                  n_episodes: int, horizon: int, seed: int):
    """act_fn(obs_stack) -> actions[n_players] deterministic."""
    returns, completions = [], []
    for e in range(n_episodes):
        obs = env.reset(seed=seed + e)
        total = 0.0
        info = {"food_remaining": env.n_food}
        for _ in range(horizon):
            a = act_fn(obs)
            obs, r, done, info = env.step(a)
            total += r
            if done: break
        returns.append(total)
        completions.append(1.0 - info["food_remaining"] / env.n_food)
    return float(np.mean(returns)), float(np.mean(completions))


# ---------------------------------------------------------------------------
# Log schema (identical across algorithms).
# ---------------------------------------------------------------------------
def make_log_stub(cfg_dict, extras: dict):
    log = {"config": cfg_dict, **extras, "eval": [], "stability": []}
    return log


def dump_log(log_path: str, log: dict):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
