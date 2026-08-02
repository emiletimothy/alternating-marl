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
We inject a virtual global agent ("dispatcher") whose action at each step
is a *target food ID* broadcast to all local agents.

- Dispatcher observation:
    * global food-status vector (which food are still present, one-hot per food)
    * k-subsample histogram of agent positions over a coarse (R x R) region grid
    * currently-broadcast target food (one-hot)
  Dimension: n_food + R*R + n_food.

- Dispatcher action: which of n_food items to assign as team target
  (n_ga = n_food discrete actions).

- Local (per-agent) observation:
    * standard LBF per-agent obs (flattened), of dim d_lbf
    * relative offset (dx, dy, level) of the currently-assigned target food
  Dimension: d_lbf + 3.

- Local action: LBF native 6-way discrete action.

- Reward decomposition (evaluated per env step):
    * r_g = team reward (raw LBF reward summed across agents this step)
    * r_l = r_g + alpha * potential_shaping_to_target
      where potential_shaping is a small manhattan-distance shaping term
      that vanishes when the target is collected. `alpha` is annealed to 0
      by the end of training so that final policies are evaluated on the
      raw team reward.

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
                 shaping_alpha: float = 0.05,
                 seed: int = 0):
        self.env_id = env_id
        self.env = gym.make(env_id)
        # Metadata
        # lbforaging exposes n_agents / players via env internals; parse from id as fallback.
        self.n_players = int(env_id.split("-")[2].rstrip("p"))
        self.n_food = int(env_id.split("-")[3].rstrip("f"))
        grid_str = env_id.split("-")[1]
        self.grid_size = int(grid_str.split("x")[0])
        self.k = min(k, self.n_players)
        self.R = n_regions_per_side
        self.n_regions = self.R * self.R

        # Dispatcher: n_food target choices
        self.n_ga = self.n_food
        # Local: LBF native 6 actions
        self.n_al = 6

        # Observation dims
        self.d_local_lbf = 3 * self.n_food + 3 * self.n_players
        self.d_local = self.d_local_lbf + 3  # + (dx, dy, target_level)
        self.d_global = self.n_food + self.n_regions + self.n_food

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
        r_g = r_team

        # Potential-based shaping toward the (still-alive) assigned target.
        shaping = self._compute_shaping()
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
        idx = self._rng.choice(self.n_players, size=self.k, replace=False)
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
        target_onehot = np.zeros(self.n_food, dtype=np.float32)
        target_onehot[self._current_target] = 1.0
        return np.concatenate([food_status, hist, target_onehot])

    def _make_local_obs_all(self):
        """Per-agent local obs, restricted to the same k-observability budget
        the baselines face: each agent sees at most k-1 randomly-chosen
        teammate slots per step (masked to -1 otherwise). The extra
        dispatcher-assigned target-food offset is appended on top."""
        target_food = self._current_target
        # k-subsample mask: keep k-1 other-agent slots per agent
        n_visible_others = max(0, min(self.k - 1, self.n_players - 1))
        other_start = 3 * self.n_food + 3

        obs_out = np.zeros((self.n_players, self.d_local), dtype=np.float32)
        for i in range(self.n_players):
            oi = self._last_agent_obs[i].copy()
            if n_visible_others < self.n_players - 1:
                keep = self._rng.choice(self.n_players - 1,
                                        size=n_visible_others, replace=False)
                for j in range(self.n_players - 1):
                    if j in keep:
                        continue
                    s = other_start + 3 * j
                    oi[s:s + 3] = -1.0

            fp, fl, sp, _slvl, _op, _olvl = _parse_agent_obs(
                self._last_agent_obs[i], self.n_food, self.n_players)
            tf_row, tf_col = fp[target_food]
            tf_lvl = fl[target_food]
            if tf_row < 0:
                dx = dy = 0.0; lvl = 0.0
            else:
                dx = (tf_row - sp[0]) / max(self.grid_size, 1)
                dy = (tf_col - sp[1]) / max(self.grid_size, 1)
                lvl = float(tf_lvl)
            obs_out[i] = np.concatenate([oi, np.array([dx, dy, lvl], dtype=np.float32)])
        return obs_out

    # ------------------------------------------------------------------
    # Reward shaping
    # ------------------------------------------------------------------
    def _compute_shaping(self):
        """Small negative distance to assigned (alive) target, mean over agents.
        Zero if the target has been collected."""
        if not self._food_alive[self._current_target]:
            return 0.0
        positions, fp, _fl = self._all_agent_positions()
        tf = fp[self._current_target]
        if tf[0] < 0:
            return 0.0
        # Normalised negative mean manhattan distance
        d = np.mean(np.abs(positions - tf).sum(axis=1)) / (2 * self.grid_size)
        return -float(d)

    # ------------------------------------------------------------------
    # Communication cost (bits per env step for the dispatcher observation)
    # ------------------------------------------------------------------
    def comm_bits_per_step(self):
        return int(self.k * np.ceil(np.log2(self.grid_size ** 2)))
