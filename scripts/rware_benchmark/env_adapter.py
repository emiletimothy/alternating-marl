"""
Hierarchical wrapper around RWARE (uoe-agents/robotic-warehouse, `rware`
package on PyPI, v2.0.0 — native gymnasium API).

Why a coordinator layer for RWARE
---------------------------------
The Nash-mean-field alternating-BR problem template assumes
"one global controller + homogeneous local population". RWARE ships as a
flat decentralised MARL task: N homogeneous robots on a warehouse grid,
each with a small 3x3 sensor obs, must fetch requested shelves and deliver
them to workstations. There is no native central coordinator.

We inject one: a *dispatcher* whose action every step is a broadcast
priority target — one of

    { requested shelves } ∪ { workstations } ∪ { warehouse-region centroids }

and homogeneous robots run a shared local policy that consumes the raw
RWARE per-agent obs plus the dispatcher-broadcast target as an offset.

Dispatcher observation (constructed from k robot samples with replacement
iff k > n):

    [ request-queue shelf-position histogram over R×R regions (R·R dims),
      k-sample robot-position histogram over R×R regions            (R·R),
      k-sample carrying-status frac (1),
      current-target one-hot (n_targets) ]

  d_global = 2*R*R + 1 + n_targets

Local observation (per robot, dim = 71 + 4 for `rware-*-v2`):

    [ raw rware fast_obs (71),
      (dx, dy) offset to broadcast target, normalised to [-1, 1]  (2),
      is-target-a-workstation flag (1),
      self carrying flag (1) ]

Local action space is the native rware Discrete(5):
    NOOP, FORWARD, TURN_LEFT, TURN_RIGHT, TOGGLE_LOAD.

Reward decomposition (per env step)
-----------------------------------
    r_g = team_reward = sum(rware_rewards)     # +1 per successful delivery
    r_l = r_g + alpha * progress      # one value per robot: how much
                                      # closer it moved to the target.
                                      # alpha is annealed to 0

Communication cost (bits/env step)
----------------------------------
Dispatcher receives k robot positions, log2(H·W) bits each:
    comm_bits = k * ceil(log2(H·W))

Baselines' centralised critic / mixer receives n robot positions ⇒
    comm_bits = n * ceil(log2(H·W))
"""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    import rware  # noqa: F401  (registers rware-* envs)
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "rware>=2.0.0 and gymnasium are required. Install with:\n"
        "    pip install rware gymnasium"
    ) from e


class HierarchicalRWARE:
    """(dispatcher, homogeneous locals) MARL wrapper for RWARE.

    Parameters
    ----------
    env_id : str
        e.g. "rware-small-16ag-v2".
    k : int
        Dispatcher subsample size (# robot positions observed per step).
        Sampling is with replacement iff k > n_agents.
    n_regions_per_side : int
        Coarse region-grid resolution. Default 3 → 9 histogram bins.
    shaping_alpha : float
        Initial potential-shaping weight for local reward (annealed to 0).
    pickup_bonus : float
        Auxiliary bonus per newly-picked-up-requested-shelf (annealed to 0).
        Added to both r_g and r_l to bootstrap RWARE's otherwise-sparse
        delivery reward. Raw team return is still logged in info dict for
        eval-time metrics, so this only affects training-time gradients.
    seed : int
    """

    def __init__(self,
                 env_id: str = "rware-small-16ag-v2",
                 k: int = 4,
                 n_regions_per_side: int = 3,
                 shaping_alpha: float = 0.5,
                 pickup_bonus: float = 0.05,
                 seed: int = 0):
        self.env_id = env_id
        self.env = gym.make(env_id)
        base = self.env.unwrapped
        self.n_players = int(base.n_agents)
        # rware stores grid_size as (rows, cols). Goals coords are (x, y)
        # with x = column, y = row (see rware source). We just take the
        # per-side max as the "coord range" for normalisation.
        gh, gw = base.grid_size
        self.grid_h, self.grid_w = int(gh), int(gw)
        # Delivery goals (workstations): fixed list of (x, y).
        self.goals = [(int(gx), int(gy)) for (gx, gy) in base.goals]
        self.n_goals = len(self.goals)
        # Request queue is a fixed-size ring of shelves needing delivery.
        self.request_queue_size = int(base.request_queue_size)

        self.k = int(k)
        self.R = int(n_regions_per_side)
        self.n_regions = self.R * self.R
        # Dispatcher target menu:
        #   [0, m_req)                : priority requested-shelf slot i
        #   [m_req, m_req + n_goals)  : workstation j
        #   [m_req + n_goals, ...)    : warehouse-region centroid r
        self.m_req = self.request_queue_size
        self.n_ga = self.m_req + self.n_goals + self.n_regions

        # Local action space: rware native Discrete(5).
        # rware action_space is Tuple(Discrete(5), ...) per agent.
        self.n_al = int(self.env.action_space[0].n)

        # Raw rware per-agent obs dim.
        self.d_local_raw = int(self.env.observation_space[0].shape[0])
        # + (dx, dy, is_workstation, self_carry)
        self.d_local = self.d_local_raw + 4
        # Dispatcher obs: 2 region histograms + carry frac + target one-hot.
        self.d_global = 2 * self.n_regions + 1 + self.n_ga

        self.shaping_alpha = shaping_alpha
        self._alpha_current = shaping_alpha
        self.pickup_bonus = pickup_bonus
        self._pickup_current = pickup_bonus
        self.seed = seed
        self._rng = np.random.default_rng(seed)

        # State
        self._last_agent_obs = None
        self._current_target = 0                # dispatcher action
        self._current_target_xy = self._target_xy_for_action(0)
        self._episode_steps = 0

    # ------------------------------------------------------------------
    def set_shaping_weight(self, frac: float):
        f = float(np.clip(frac, 0.0, 1.0))
        self._alpha_current = self.shaping_alpha * f
        self._pickup_current = self.pickup_bonus * f

    def _requested_carrying_ids(self) -> set:
        """Set of shelf ids currently being carried AND currently requested."""
        base = self.env.unwrapped
        req_ids = {s.id for s in base.request_queue}
        return {ag.carrying_shelf.id for ag in base.agents
                if ag.carrying_shelf is not None
                and ag.carrying_shelf.id in req_ids}

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None):
        s = self._rng.integers(0, 2**31 - 1) if seed is None else seed
        obs, _info = self.env.reset(seed=int(s))
        self._last_agent_obs = [np.asarray(o, dtype=np.float32) for o in obs]
        self._episode_steps = 0
        self._current_target = 0
        self._current_target_xy = self._target_xy_for_action(0)
        return self._make_global_obs(), self._make_local_obs_all()

    # ------------------------------------------------------------------
    def step(self, a_g: int, a_l_vec: np.ndarray):
        self._current_target = int(a_g) % self.n_ga
        self._current_target_xy = self._target_xy_for_action(self._current_target)

        pre_pickups = self._requested_carrying_ids()
        dist_before = self._target_distances()

        action_tuple = tuple(int(a) for a in a_l_vec)
        obs, rewards, term, trunc, _info = self.env.step(action_tuple)
        self._last_agent_obs = [np.asarray(o, dtype=np.float32) for o in obs]
        self._episode_steps += 1

        post_pickups = self._requested_carrying_ids()
        new_pickups = len(post_pickups - pre_pickups)

        # rware may return per-agent rewards as list/ndarray.
        r_team = float(np.sum(np.asarray(rewards, dtype=np.float64)))
        pickup_bonus = self._pickup_current * float(new_pickups)
        progress = dist_before - self._target_distances()
        # Both r_g and r_l see the pickup bonus (bootstraps sparse team
        # reward). r_l additionally rewards each robot's own progress
        # toward the assigned target. Both terms anneal to zero over training.
        r_g = r_team + pickup_bonus
        r_l = r_team + pickup_bonus + self._alpha_current * progress

        done = bool(term or trunc)
        return (self._make_global_obs(),
                self._make_local_obs_all(),
                r_g, r_l, done,
                {"team_reward": r_team,
                 "n_deliveries": int(r_team),
                 "n_new_pickups": int(new_pickups),
                 "episode_steps": self._episode_steps})

    # ------------------------------------------------------------------
    # Dispatcher target menu
    # ------------------------------------------------------------------
    def _target_xy_for_action(self, a_g: int) -> tuple[int, int]:
        """Resolve dispatcher action index → (x, y) grid coord."""
        base = self.env.unwrapped
        a = int(a_g) % self.n_ga
        if a < self.m_req:
            # Priority slot within request queue. Address by rank; if queue
            # is shorter than slot, wrap to first entry.
            queue = list(base.request_queue) if base.request_queue else []
            if len(queue) == 0:
                return self.goals[0]
            shelf = queue[a % len(queue)]
            return (int(shelf.x), int(shelf.y))
        a -= self.m_req
        if a < self.n_goals:
            return self.goals[a]
        a -= self.n_goals
        # Region-centroid: cell at the centre of region-block (br, bc).
        br = a // self.R
        bc = a % self.R
        cy = int((br + 0.5) * self.grid_h / self.R)
        cx = int((bc + 0.5) * self.grid_w / self.R)
        return (cx, cy)

    def _target_is_workstation(self) -> bool:
        a = int(self._current_target) % self.n_ga
        return (self.m_req <= a < self.m_req + self.n_goals)

    # ------------------------------------------------------------------
    # Observation construction
    # ------------------------------------------------------------------
    def _all_agent_states(self):
        """Return arrays: pos (n, 2), carry_flag (n,)."""
        base = self.env.unwrapped
        pos = np.zeros((self.n_players, 2), dtype=np.float32)
        carry = np.zeros(self.n_players, dtype=np.float32)
        for i, ag in enumerate(base.agents):
            pos[i, 0] = float(ag.x)
            pos[i, 1] = float(ag.y)
            carry[i] = 1.0 if ag.carrying_shelf is not None else 0.0
        return pos, carry

    def _region_hist(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        hist = np.zeros(self.n_regions, dtype=np.float32)
        for x, y in zip(xs, ys):
            if x < 0 or y < 0:
                continue
            bc = min(int(x * self.R / max(self.grid_w, 1)), self.R - 1)
            br = min(int(y * self.R / max(self.grid_h, 1)), self.R - 1)
            hist[br * self.R + bc] += 1.0
        if hist.sum() > 0:
            hist /= hist.sum()
        return hist

    def _make_global_obs(self):
        pos, carry = self._all_agent_states()
        replace = self.k > self.n_players
        idx = self._rng.choice(self.n_players, size=self.k, replace=replace)
        sample_pos = pos[idx]
        sample_carry = carry[idx]
        robot_hist = self._region_hist(sample_pos[:, 0], sample_pos[:, 1])
        # Requested-shelf histogram (using all requested shelves, this is the
        # dispatcher's "task queue" summary and does not add per-step
        # per-agent communication — it's a fixed environment side-channel).
        base = self.env.unwrapped
        req_xs = np.array([s.x for s in base.request_queue], dtype=np.float32)
        req_ys = np.array([s.y for s in base.request_queue], dtype=np.float32)
        shelf_hist = self._region_hist(req_xs, req_ys)
        carry_frac = np.array([float(sample_carry.mean())], dtype=np.float32)
        target_onehot = np.zeros(self.n_ga, dtype=np.float32)
        target_onehot[self._current_target] = 1.0
        return np.concatenate([shelf_hist, robot_hist, carry_frac, target_onehot])

    def _make_local_obs_all(self):
        pos, carry = self._all_agent_states()
        tx, ty = self._current_target_xy
        is_ws = 1.0 if self._target_is_workstation() else 0.0
        obs_out = np.zeros((self.n_players, self.d_local), dtype=np.float32)
        for i in range(self.n_players):
            base_obs = self._last_agent_obs[i]
            dx = (tx - pos[i, 0]) / max(self.grid_w, 1)
            dy = (ty - pos[i, 1]) / max(self.grid_h, 1)
            obs_out[i] = np.concatenate([
                base_obs,
                np.array([dx, dy, is_ws, carry[i]], dtype=np.float32),
            ])
        return obs_out

    # ------------------------------------------------------------------
    # Distances used to reward progress toward the assigned target.
    # ------------------------------------------------------------------
    def _target_distances(self):
        """Each robot's normalised Manhattan distance to the target."""
        pos, _ = self._all_agent_states()
        tx, ty = self._current_target_xy
        d = np.abs(pos[:, 0] - tx) + np.abs(pos[:, 1] - ty)
        return d / max(self.grid_h + self.grid_w, 1)

    # ------------------------------------------------------------------
    def comm_bits_per_step(self) -> int:
        area = max(self.grid_h * self.grid_w, 2)
        return int(self.k * np.ceil(np.log2(area)))
