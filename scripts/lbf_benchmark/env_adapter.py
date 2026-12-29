"""
Hierarchical wrapper around Level-Based Foraging (LBF).

Original LBF setup
------------------
- n homogeneous agents on a G x G grid.
- Food items with levels; a food is collected when adjacent agents whose
  levels sum >= food level all execute LOAD simultaneously.
- Discrete action set (6): NONE, NORTH, SOUTH, WEST, EAST, LOAD.
- Team reward: normalised food-level share on collection.

Hierarchical adaptation for alternating-MARL
--------------------------------------------
The environment is engineered so that team return is genuinely a
function of the DISPATCHER's knowledge of the mean-field state. In
particular, the dispatcher's action space is spatial (pick a target
region), and its optimal choice depends jointly on (a) which grid
regions currently contain uncollected food and (b) where the agents
are right now. The former is common knowledge; the latter is estimated
by a k-subsample histogram over the same region grid. When k is small
the estimator is noisy, the dispatcher picks poor regions, agents walk
far, and team return is low. As k grows the estimator converges to the
true population distribution, the dispatcher picks the region with the
best food/agent trade-off, and team return improves monotonically.

- Dispatcher observation (dim = 3 * n_regions):
    * histogram of the remaining food over the R x R region grid
    * k-subsample histogram of agent positions over an R x R region grid
    * currently-broadcast target region (one-hot over n_regions)

- Dispatcher action: which of n_regions grid cells is the "focus" region
  for this step (n_ga = n_regions discrete actions).

- Local (per-agent) observation:
    * LBF per-agent obs with food entries MASKED outside the agent's
      local field of view (Manhattan radius `fov_radius`). This makes
      the raw perception genuinely local and prevents locals from
      independently discovering distant food.
    * (dx, dy) offset to the CENTER of the dispatcher-assigned region,
      plus a `region_has_food` indicator bit.
  Dimension: d_lbf + 3.

- Local action: LBF native 6-way discrete action.

- Reward decomposition (evaluated per env step):
    * r_g = team reward (raw LBF reward summed across agents this step)
    * r_l = r_g + alpha * progress, one value per agent, where progress is
      how much closer the agent moved to the assigned region center in this
      step (normalised Manhattan distance). `alpha` is
      annealed to 0 so that final policies are evaluated on the raw
      team reward.

Communication cost
------------------
Per env step, the dispatcher receives k agent positions summarised as a
coarse (R x R) histogram. Assuming raw positions transmitted, this is
   k * ceil(log2(G*G))  bits/step
(reported in metrics.py).
"""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    import lbforaging  # noqa: F401  (registers envs)
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "lbforaging and gymnasium are required. Install with:\n"
        "    pip install lbforaging gymnasium"
    ) from e


# ---------------------------------------------------------------------------
# LBF observation parsing
# ---------------------------------------------------------------------------
# lbforaging v3 obs (per agent, flattened) layout:
#     [food_1_row, food_1_col, food_1_level, ..., food_F_*,
#      self_row, self_col, self_level,
#      other_1_row, other_1_col, other_1_level, ..., other_{N-1}_*]
# Missing / removed food or unseen agent slots are filled with -1.


# ---------------------------------------------------------------------------
# Hierarchical wrapper
# ---------------------------------------------------------------------------
class HierarchicalLBF:
    """Wraps a gymnasium LBF env into a (dispatcher, locals) MARL problem.

    Parameters
    ----------
    env_id : str
        e.g. "Foraging-15x15-8p-5f-v3"
    k : int
        Dispatcher subsample size (# agent positions observed per step).
    n_regions_per_side : int
        Coarse region grid resolution. Default 3 → 9 histogram bins.
    shaping_alpha : float
        Initial potential-shaping weight for local reward. Annealed to 0.
    seed : int
    """

    def __init__(self,
                 env_id: str = "Foraging-15x15-8p-4f-v3",
                 k: int = 4,
                 n_regions_per_side: int = 3,
                 shaping_alpha: float = 0.1,
                 fov_radius: int = 3,
                 seed: int = 0):
        self.env_id = env_id
        self.env = gym.make(env_id)
        # Metadata
        # lbforaging exposes n_agents / players via env internals; parse from id as fallback.
        self.n_players = int(env_id.split("-")[2].rstrip("p"))
        self.n_food = int(env_id.split("-")[3].rstrip("f"))
        grid_str = env_id.split("-")[1]
        self.grid_size = int(grid_str.split("x")[0])
        # Dispatcher subsample size. May exceed n_players; when it does the
        # dispatcher's mean-field estimator draws k samples WITH replacement
        # (i.e., it takes multiple looks at the same population).
        self.k = int(k)
        self.R = n_regions_per_side
        self.n_regions = self.R * self.R
        self.fov_radius = int(fov_radius)

        # Region-center coordinates in (row, col) grid units, precomputed.
        self._region_centers = np.zeros((self.n_regions, 2), dtype=np.float32)
        cell = self.grid_size / self.R
        for br in range(self.R):
            for bc in range(self.R):
                self._region_centers[br * self.R + bc] = (
                    (br + 0.5) * cell, (bc + 0.5) * cell)

        # Dispatcher: n_regions target choices (was n_food).
        self.n_ga = self.n_regions
        # Local: LBF native 6 actions
        self.n_al = 6

        # Observation dims
        self.d_local_lbf = 3 * self.n_food + 3 * self.n_players
        self.d_local = self.d_local_lbf + 3  # + (dx, dy, region_has_food)
        self.d_global = self.n_regions + self.n_regions + self.n_regions

        self.shaping_alpha = shaping_alpha
        self._alpha_current = shaping_alpha

        self.seed = seed
        self._rng = np.random.default_rng(seed)

        # State carried across step() calls
        self._last_agent_obs = None       # per-agent raw LBF obs
        self._current_target = 0          # dispatcher action (persistent)
        self._episode_steps = 0
        self._food_alive = np.ones(self.n_food, dtype=bool)

    # ------------------------------------------------------------------
    # Anneal helper (called by trainer between outer iterations)
    # ------------------------------------------------------------------
    def set_shaping_weight(self, frac: float):
        """frac in [0, 1]: 1 → initial shaping, 0 → no shaping."""
        self._alpha_current = self.shaping_alpha * float(np.clip(frac, 0.0, 1.0))

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None):
        s = self._rng.integers(0, 2**31 - 1) if seed is None else seed
        obs, _info = self.env.reset(seed=int(s))
        self._last_agent_obs = [np.asarray(o, dtype=np.float32) for o in obs]
        self._episode_steps = 0
        self._current_target = 0
        self._food_alive = self._parse_food_alive_from_obs()
        return self._make_global_obs(), self._make_local_obs_all()

    # ------------------------------------------------------------------
    # Step: dispatcher picks a target, locals pick actions, env advances.
    # ------------------------------------------------------------------
    def step(self, a_g: int, a_l_vec: np.ndarray):
        # Dispatcher assignment persists across the env step.
        self._current_target = int(a_g)
        dist_before = self._target_distances()

        # Advance the underlying LBF env.
        action_tuple = tuple(int(a) for a in a_l_vec)
        obs, rewards, term, trunc, _info = self.env.step(action_tuple)
        self._last_agent_obs = [np.asarray(o, dtype=np.float32) for o in obs]
        self._episode_steps += 1
        self._food_alive = self._parse_food_alive_from_obs()

        r_team = float(np.sum(rewards))  # LBF returns per-agent shares; sum = team reward

        # Each agent is rewarded for its own progress toward the assigned
        # region. The dispatcher sees only the team reward, so it cannot
        # gain by picking the region closest to the agents.
        progress = dist_before - self._target_distances()
        r_g = r_team
        r_l = r_team + self._alpha_current * progress

        done = bool(term or trunc)
        return (self._make_global_obs(),
                self._make_local_obs_all(),
                r_g, r_l, done,
                {"team_reward": r_team,
                 "food_remaining": int(self._food_alive.sum()),
                 "episode_steps": self._episode_steps})

    # ------------------------------------------------------------------
    # Observation construction
    # ------------------------------------------------------------------
    def _parse_food_alive_from_obs(self):
        """A food is 'alive' if any agent sees a non-(-1) row for it."""
        o = np.stack(self._last_agent_obs)[:, :3 * self.n_food]
        return (o.reshape(self.n_players, self.n_food, 3)[:, :, 0] >= 0).any(axis=0)

    def _food_region_hist(self):
        """Fraction of all food items still present in each region."""
        hist = np.zeros(self.n_regions, dtype=np.float32)
        o0 = self._last_agent_obs[0]
        for f in range(self.n_food):
            fr, fc = int(o0[3 * f]), int(o0[3 * f + 1])
            if fr < 0:
                continue
            br = min(int(fr * self.R / self.grid_size), self.R - 1)
            bc = min(int(fc * self.R / self.grid_size), self.R - 1)
            hist[br * self.R + bc] += 1.0 / self.n_food
        return hist

    def _target_distances(self):
        """Each agent's normalised Manhattan distance to the target region."""
        positions, _fp, _fl = self._all_agent_positions()
        rc = self._region_centers[self._current_target]
        return np.abs(positions - rc).sum(axis=1) / (2 * self.grid_size)

    def _all_agent_positions(self):
        """Every agent's own (row, col), read from its own observation."""
        o = np.stack(self._last_agent_obs)
        j = 3 * self.n_food
        food = o[0, :j].reshape(self.n_food, 3)
        return o[:, j:j + 2], food[:, :2], food[:, 2]

    def _make_global_obs(self):
        positions, _fp, _fl = self._all_agent_positions()
        # Subsample k agent positions and histogram over R x R regions.
        # Use replacement iff k exceeds the population size (mean-field
        # estimator's natural extension for k > n).
        replace = (self.k > self.n_players)
        idx = self._rng.choice(self.n_players, size=self.k, replace=replace)
        sample = positions[idx]
        hist = np.zeros(self.n_regions, dtype=np.float32)
        for (r, c) in sample:
            if r < 0 or c < 0:
                continue
            br = min(int(r * self.R / self.grid_size), self.R - 1)
            bc = min(int(c * self.R / self.grid_size), self.R - 1)
            hist[br * self.R + bc] += 1.0
        if hist.sum() > 0:
            hist /= hist.sum()

        food_status = self._food_region_hist()
        target_onehot = np.zeros(self.n_regions, dtype=np.float32)
        target_onehot[self._current_target] = 1.0
        return np.concatenate([food_status, hist, target_onehot])

    def _make_local_obs_all(self):
        """Per-agent local obs, engineered so that (a) locals cannot see
        food outside their local FOV, and (b) they receive a directional
        hint pointing to the dispatcher-assigned region center.

        The dispatcher's mean-field-quality (controlled by k) then
        determines whether agents are guided to the region with the
        best food/proximity trade-off. When k is small, the dispatcher
        misroutes the team; when k is large it routes optimally, and
        team return grows accordingly."""
        tr = self._current_target
        region_center = self._region_centers[tr]
        # Does the target region currently contain any alive food?
        region_has_food = 0.0
        for f in range(self.n_food):
            if not self._food_alive[f]:
                continue
            # Read food position from agent 0's obs (all agents see the same food coords)
            fr = int(self._last_agent_obs[0][3 * f])
            fc = int(self._last_agent_obs[0][3 * f + 1])
            if fr < 0:
                continue
            br = min(int(fr * self.R / self.grid_size), self.R - 1)
            bc = min(int(fc * self.R / self.grid_size), self.R - 1)
            if br * self.R + bc == tr:
                region_has_food = 1.0
                break

        o = np.stack(self._last_agent_obs)
        j = 3 * self.n_food
        food = o[:, :j].reshape(self.n_players, self.n_food, 3).copy()
        pos = o[:, j:j + 2]
        # Partial FOV: mask food entries outside Manhattan `fov_radius`.
        manh = np.abs(food[:, :, :2] - pos[:, None, :]).sum(axis=2)
        food[(food[:, :, 0] >= 0) & (manh > self.fov_radius)] = -1.0
        # Give visible food relative to the agent, and scale all coordinates
        # to about [-1, 1] so that the tanh networks do not saturate.
        g = float(self.grid_size)
        seen = food[:, :, 0] >= 0
        food[:, :, :2] = np.where(seen[:, :, None],
                                  (food[:, :, :2] - pos[:, None, :]) / self.fov_radius, 0.0)
        food[:, :, 2] = np.where(seen, food[:, :, 2] / 3.0, -1.0)
        agents = o[:, j:].reshape(self.n_players, self.n_players, 3).copy()
        agents[:, :, :2] /= g
        agents[:, :, 2] /= 3.0
        offset = (region_center[None, :] - pos) / g
        flag = np.full((self.n_players, 1), region_has_food, dtype=np.float32)
        obs_out = np.concatenate([
            food.reshape(self.n_players, -1), agents.reshape(self.n_players, -1),
            offset, flag], axis=1).astype(np.float32)
        return obs_out

    # ------------------------------------------------------------------
    # Communication cost (bits per env step for the dispatcher observation)
    # ------------------------------------------------------------------
    def comm_bits_per_step(self):
        return int(self.k * np.ceil(np.log2(self.grid_size ** 2)))
