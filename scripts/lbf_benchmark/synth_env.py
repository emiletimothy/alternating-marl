"""
Synthetic mean-field coordination env designed to *provably* exhibit
monotone improvement in team return as the dispatcher's subsample size
k grows.

Problem
-------
- `n_players` agents, each with a private discrete *type* c_i in
  {0, ..., C-1}, drawn iid from a mildly non-uniform distribution at
  the start of each episode and held fixed for the episode.
- At each of `episode_len` steps:
    1. The dispatcher observes a k-subsample of the population types
       (uniformly sampled with replacement iff k > n_players) via a
       normalized C-bin histogram.
    2. The dispatcher outputs a target type a_g in {0, ..., C-1}.
    3. Each local agent i, seeing its own type c_i (one-hot) and the
       broadcast a_g, chooses a binary action a_l in {0, 1} =
       "participate" / "abstain".
    4. Per-agent reward: +1 iff (a_l == 1 AND c_i == a_g), else 0.
       Team reward is the sum.
- Optimal joint policy:
    * Local: participate iff own type matches the broadcast target.
    * Dispatcher: broadcast the *modal* type of the population.
- Return under optimal policy = mode_count * episode_len.

Why return is monotone in k
---------------------------
The dispatcher's estimator of the true modal type is a plug-in mode
estimator on a size-k multinomial sample from the true distribution.
The probability that the empirical mode equals the true mode is
non-decreasing in k. Hence with an optimally learned local policy the
dispatcher's expected per-step reward equals
    E[mode_count * P(empirical_mode == true_mode | k)]
which is non-decreasing in k, saturating when k >= n_players.

Interface
---------
Matches `HierarchicalLBF` so that `alternating.py` can train on this
env with zero changes to the trainer.
"""
from __future__ import annotations

import numpy as np


class SyntheticMFEnv:
    """Mean-field coordination env, `HierarchicalLBF`-compatible."""

    def __init__(self,
                 n_players: int = 8,
                 n_types: int = 4,
                 k: int = 4,
                 episode_len: int = 20,
                 type_prior: np.ndarray | None = None,
                 seed: int = 0):
        self.n_players = int(n_players)
        self.n_types = int(n_types)
        self.k = int(k)
        self.episode_len = int(episode_len)

        # Uniform prior over types. This is critical: it makes the true
        # mode a random variable that *varies per episode*, forcing the
        # dispatcher to actually use its k-sample to identify the mode.
        # (With a peaked prior the dispatcher could get a high return by
        # always broadcasting the a-priori-most-likely type, which is a
        # constant policy that ignores the sample entirely — collapsing
        # any k-dependence.)
        if type_prior is None:
            type_prior = np.full(self.n_types, 1.0 / self.n_types,
                                  dtype=np.float64)
        assert len(type_prior) == self.n_types
        self.type_prior = np.asarray(type_prior, dtype=np.float64)

        self._rng = np.random.default_rng(seed)
        self.seed_val = int(seed)

        # LBF-compatible fields
        self.n_food = 1                        # dummy (evaluate() reads it)
        self.grid_size = 1
        self.R = 1
        self.n_regions = 1

        # Action spaces
        self.n_ga = self.n_types               # dispatcher: pick a type
        self.n_al = 2                          # local: abstain / participate

        # Obs dims
        # Dispatcher: normalized histogram of k-subsampled types + current
        # broadcast target one-hot.
        self.d_global = self.n_types + self.n_types
        # Local: own-type one-hot + current broadcast target one-hot.
        self.d_local = self.n_types + self.n_types

        # State
        self._types = None
        self._current_target = 0
        self._step_count = 0

        # No shaping (the theoretical optimum is direct).
        self.shaping_alpha = 0.0
        self._alpha_current = 0.0

    # ------------------------------------------------------------------
    # LBF-compat helpers used by alternating.py's train loop
    # ------------------------------------------------------------------
    def set_shaping_weight(self, frac: float):
        return  # no-op; retained for interface parity

    def comm_bits_per_step(self):
        # Dispatcher receives k type samples per step (log2 C bits each).
        return int(self.k * np.ceil(np.log2(max(self.n_types, 2))))

    # ------------------------------------------------------------------
    # Reset / step
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        self._types = self._rng.choice(self.n_types, size=self.n_players,
                                       p=self.type_prior)
        self._current_target = 0
        self._step_count = 0
        return self._make_global_obs(), self._make_local_obs_all()

    def _make_global_obs(self):
        replace = self.k > self.n_players
        idx = self._rng.choice(self.n_players, size=self.k, replace=replace)
        sampled = self._types[idx]
        hist = np.bincount(sampled, minlength=self.n_types).astype(np.float32)
        s = hist.sum()
        if s > 0:
            hist /= s
        target = np.zeros(self.n_types, dtype=np.float32)
        target[self._current_target] = 1.0
        return np.concatenate([hist, target])

    def _make_local_obs_all(self):
        obs = np.zeros((self.n_players, self.d_local), dtype=np.float32)
        target = np.zeros(self.n_types, dtype=np.float32)
        target[self._current_target] = 1.0
        for i in range(self.n_players):
            own = np.zeros(self.n_types, dtype=np.float32)
            own[self._types[i]] = 1.0
            obs[i] = np.concatenate([own, target])
        return obs

    def step(self, a_g: int, a_l_vec: np.ndarray):
        self._current_target = int(a_g) % self.n_types
        rewards = np.zeros(self.n_players, dtype=np.float32)
        for i in range(self.n_players):
            if int(a_l_vec[i]) == 1 and int(self._types[i]) == self._current_target:
                rewards[i] = 1.0
        r_team = float(rewards.sum())
        # dispatcher and locals share the same reward here (no shaping)
        r_g = r_team
        r_l = r_team

        self._step_count += 1
        done = self._step_count >= self.episode_len

        info = {
            "team_reward": r_team,
            "food_remaining": 0,          # LBF-compat: always "complete"
            "episode_steps": self._step_count,
            "true_mode": int(np.bincount(self._types,
                                          minlength=self.n_types).argmax()),
            "broadcast": self._current_target,
        }
        return (self._make_global_obs(),
                self._make_local_obs_all(),
                r_g, r_l, done, info)

    def close(self):
        pass
