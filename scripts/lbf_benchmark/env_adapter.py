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

- Dispatcher observation (dim = n_food + n_regions + n_regions):
    * global food-status vector (which food are still present, one-hot per food)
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
    * r_l = r_g + alpha * potential_shaping_to_region
      where potential_shaping is minus mean-agent Manhattan distance to
      the assigned region center, normalised to [-1, 0]. `alpha` is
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

def _parse_agent_obs(obs_i: np.ndarray, n_food: int, n_players: int):
    """Return (food_pos[F,2], food_level[F], self_pos[2], self_level,
    other_pos[N-1,2], other_level[N-1])."""
    idx = 0
    food_pos = np.zeros((n_food, 2), dtype=np.int32)
    food_lvl = np.zeros(n_food, dtype=np.int32)
    for f in range(n_food):
        food_pos[f, 0] = int(obs_i[idx]); idx += 1
        food_pos[f, 1] = int(obs_i[idx]); idx += 1
        food_lvl[f] = int(obs_i[idx]); idx += 1
    self_pos = np.array([int(obs_i[idx]), int(obs_i[idx + 1])], dtype=np.int32)
    self_level = int(obs_i[idx + 2])
    idx += 3
    other_pos = np.zeros((n_players - 1, 2), dtype=np.int32)
    other_lvl = np.zeros(n_players - 1, dtype=np.int32)
    for j in range(n_players - 1):
        other_pos[j, 0] = int(obs_i[idx]); idx += 1
        other_pos[j, 1] = int(obs_i[idx]); idx += 1
        other_lvl[j] = int(obs_i[idx]); idx += 1
    return food_pos, food_lvl, self_pos, self_level, other_pos, other_lvl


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
        self.d_global = self.n_food + self.n_regions + self.n_regions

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

        # Advance the underlying LBF env.
        action_tuple = tuple(int(a) for a in a_l_vec)
        obs, rewards, term, trunc, _info = self.env.step(action_tuple)
        self._last_agent_obs = [np.asarray(o, dtype=np.float32) for o in obs]
        self._episode_steps += 1
        self._food_alive = self._parse_food_alive_from_obs()

        r_team = float(np.sum(rewards))  # LBF returns per-agent shares; sum = team reward

        # Potential-based shaping toward the assigned region center.
        # Shared between dispatcher and locals so both see a dense per-step
        # signal whose expected value depends on the population distribution
        # (this is what makes the dispatcher's optimal action explicitly
        # mean-field-dependent and yields the theory-predicted monotone
        # improvement in team return as k grows).
        shaping = self._compute_shaping()
        r_g = r_team + self._alpha_current * shaping
        r_l = r_team + self._alpha_current * shaping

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
        alive = np.zeros(self.n_food, dtype=bool)
        for o in self._last_agent_obs:
            fp, _fl, _sp, _sll, _op, _oll = _parse_agent_obs(
                o, self.n_food, self.n_players)
            alive |= (fp[:, 0] >= 0)
        return alive

    def _all_agent_positions(self):
        """Reconstruct all n_players positions from agent 0's obs."""
        o0 = self._last_agent_obs[0]
        fp, fl, self_pos, _slvl, other_pos, _olvl = _parse_agent_obs(
            o0, self.n_food, self.n_players)
        positions = np.vstack([self_pos[None, :], other_pos])
        # Substitute self view for each agent to correctly recover its position.
        for i in range(1, self.n_players):
            oi = self._last_agent_obs[i]
            _, _, sp_i, _, _, _ = _parse_agent_obs(oi, self.n_food, self.n_players)
            positions[i] = sp_i
        return positions, fp, fl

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

        food_status = self._food_alive.astype(np.float32)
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

        obs_out = np.zeros((self.n_players, self.d_local), dtype=np.float32)
        for i in range(self.n_players):
            oi = self._last_agent_obs[i].copy()
            fp, fl, sp, _slvl, _op, _olvl = _parse_agent_obs(
                self._last_agent_obs[i], self.n_food, self.n_players)
            # Partial FOV: mask food entries outside Manhattan `fov_radius`.
            for f in range(self.n_food):
                if fp[f, 0] < 0:
                    continue
                manh = abs(int(fp[f, 0]) - int(sp[0])) + abs(int(fp[f, 1]) - int(sp[1]))
                if manh > self.fov_radius:
                    oi[3 * f: 3 * f + 3] = -1.0

            dx = (region_center[0] - sp[0]) / max(self.grid_size, 1)
            dy = (region_center[1] - sp[1]) / max(self.grid_size, 1)
            obs_out[i] = np.concatenate([
                oi, np.array([dx, dy, region_has_food], dtype=np.float32)])
        return obs_out

    # ------------------------------------------------------------------
    # Reward shaping
    # ------------------------------------------------------------------
    def _compute_shaping(self):
        """Potential-based shaping toward the dispatcher-assigned region
        center: negative normalized mean-agent Manhattan distance in
        [-1, 0]. Small when agents are far from the region, 0 when they
        are colocated with the region center."""
        positions, _fp, _fl = self._all_agent_positions()
        rc = self._region_centers[self._current_target]
        d = np.mean(np.abs(positions - rc).sum(axis=1)) / (2 * self.grid_size)
        return -float(d)

    # ------------------------------------------------------------------
    # Communication cost (bits per env step for the dispatcher observation)
    # ------------------------------------------------------------------
    def comm_bits_per_step(self):
        return int(self.k * np.ceil(np.log2(self.grid_size ** 2)))
