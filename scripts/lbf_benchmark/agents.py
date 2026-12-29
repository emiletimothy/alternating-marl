"""
Agents for the hierarchical LBF adaptation.

Networks are 2-layer tanh MLPs with configurable hidden width (matched
across all algorithms in the benchmark for a fair capacity comparison).

- DispatcherAgent : PPO on (global_obs) -> discrete a_g in [0, n_food)
- LocalAgentTRPO  : TRPO on (local_obs)  -> discrete a_l in [0, 6)

Both operate on env-step-budgeted training loops: the alternating trainer
counts total underlying LBF env.step() calls consumed and stops at the
budget, exactly like the baselines.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# torch.compile helper — small MLPs get modest CPU speedups (5-15%). Wrapped
# in try/except so any compile error transparently falls back to eager.
# Disable via env: `AGENTS_NO_COMPILE=1`.
# ---------------------------------------------------------------------------
_COMPILE_ENABLED = os.environ.get("AGENTS_NO_COMPILE", "0") != "1"

# Disable donated buffers so that TRPO's Hessian-vector-product path
# (which uses create_graph=True in _flat_grad) works with compiled modules.
try:
    import torch._functorch.config as _functorch_config
    _functorch_config.donated_buffer = False
except Exception:
    pass


def _maybe_compile(module: nn.Module) -> nn.Module:
    if not _COMPILE_ENABLED:
        return module
    if not hasattr(torch, "compile"):
        return module
    try:
        return torch.compile(module, dynamic=True)
    except Exception:
        return module


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class MLPPolicy(nn.Module):
    def __init__(self, in_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)

    def probs(self, x):
        return F.softmax(self.net(x), dim=-1)


class MLPValue(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def num_params(*modules):
    return sum(p.numel() for m in modules for p in m.parameters())


# ---------------------------------------------------------------------------
# Rollout buffer (single-stream, on-policy)
# ---------------------------------------------------------------------------
class RolloutBuffer:
    def __init__(self):
        self.obs, self.actions, self.rewards, self.dones, self.values = \
            [], [], [], [], []

    def add(self, o, a, r, d, v):
        self.obs.append(np.asarray(o, dtype=np.float32))
        self.actions.append(int(a))
        self.rewards.append(float(r))
        self.dones.append(bool(d))
        self.values.append(float(v))

    def gae(self, gamma: float, lam: float, last_value: float):
        T = len(self.rewards)
        adv = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(T)):
            next_v = last_value if t == T - 1 else self.values[t + 1]
            next_nonterm = 1.0 - float(self.dones[t])
            delta = self.rewards[t] + gamma * next_v * next_nonterm - self.values[t]
            last_gae = delta + gamma * lam * next_nonterm * last_gae
            adv[t] = last_gae
        ret = adv + np.asarray(self.values, dtype=np.float32)
        return adv, ret

    def tensors(self):
        return (torch.from_numpy(np.stack(self.obs)),
                torch.tensor(self.actions, dtype=torch.long),
                torch.tensor(self.rewards, dtype=torch.float32))

    def clear(self):
        self.obs.clear(); self.actions.clear(); self.rewards.clear()
        self.dones.clear(); self.values.clear()

    def __len__(self):
        return len(self.obs)


# ---------------------------------------------------------------------------
# Dispatcher — PPO
# ---------------------------------------------------------------------------
class DispatcherAgent:
    """PPO agent for the dispatcher (target-food classifier over time)."""

    def __init__(self, in_dim: int, n_actions: int, hidden: int = 128,
                 lr: float = 3e-4, gamma: float = 0.99, lam: float = 0.95,
                 clip_eps: float = 0.2, entropy_coeff: float = 0.01,
                 value_coeff: float = 0.5, n_epochs: int = 2,
                 minibatch_size: int = 256):
        self.policy = _maybe_compile(MLPPolicy(in_dim, n_actions, hidden))
        self.value = _maybe_compile(MLPValue(in_dim, hidden))
        self.opt = torch.optim.Adam(
            list(self.policy.parameters()) + list(self.value.parameters()), lr=lr)
        self.gamma = gamma; self.lam = lam
        self.clip_eps = clip_eps
        self.entropy_coeff = entropy_coeff; self.value_coeff = value_coeff
        self.n_epochs = n_epochs
        self.minibatch_size = minibatch_size
        self.buffer = RolloutBuffer()
        self.n_actions = n_actions
        self.in_dim = in_dim
        self.last_grad_norm = 0.0
        self.last_kl = 0.0

    def act(self, obs, deterministic=False):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
            logits = self.policy(x)[0]
            probs = F.softmax(logits, dim=-1)
            v = float(self.value(x).item())
        if deterministic:
            a = int(torch.argmax(probs).item())
        else:
            a = int(torch.distributions.Categorical(probs=probs).sample().item())
        return a, v

    def update(self, last_value: float):
        if len(self.buffer) == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "kl": 0.0}
        adv, ret = self.buffer.gae(self.gamma, self.lam, last_value)
        obs_t, act_t, _ = self.buffer.tensors()
        adv_t = torch.from_numpy(adv); ret_t = torch.from_numpy(ret)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        with torch.no_grad():
            old_logits = self.policy(obs_t)
            old_log_probs = torch.distributions.Categorical(logits=old_logits).log_prob(act_t)

        N = obs_t.shape[0]
        total_pol, total_val, total_kl = 0.0, 0.0, 0.0
        for _ in range(self.n_epochs):
            perm = torch.randperm(N)
            for start in range(0, N, self.minibatch_size):
                idx = perm[start:start + self.minibatch_size]
                logits = self.policy(obs_t[idx])
                dist = torch.distributions.Categorical(logits=logits)
                log_probs = dist.log_prob(act_t[idx])
                ratio = torch.exp(log_probs - old_log_probs[idx])
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_t[idx]
                pol_loss = -torch.min(surr1, surr2).mean()
                v_pred = self.value(obs_t[idx])
                val_loss = F.mse_loss(v_pred, ret_t[idx])
                ent = dist.entropy().mean()
                loss = pol_loss + self.value_coeff * val_loss - self.entropy_coeff * ent

                self.opt.zero_grad()
                loss.backward()
                gn = nn.utils.clip_grad_norm_(
                    list(self.policy.parameters()) + list(self.value.parameters()), 1.0)
                self.opt.step()
                self.last_grad_norm = float(gn)
                total_pol += float(pol_loss.item())
                total_val += float(val_loss.item())

        with torch.no_grad():
            new_logits = self.policy(obs_t)
            new_log_probs = torch.distributions.Categorical(logits=new_logits).log_prob(act_t)
            total_kl = float((old_log_probs - new_log_probs).mean().item())
        self.last_kl = total_kl

        self.buffer.clear()
        n_steps = max(1, self.n_epochs * (N // max(1, self.minibatch_size)))
        return {"policy_loss": total_pol / n_steps,
                "value_loss": total_val / n_steps,
                "kl": total_kl}


# ---------------------------------------------------------------------------
# Local agent — TRPO with shared policy across n_players
# ---------------------------------------------------------------------------
def _flat_params(module):
    return torch.cat([p.data.reshape(-1) for p in module.parameters()])


def _set_flat_params(module, flat):
    idx = 0
    for p in module.parameters():
        n = p.numel()
        p.data.copy_(flat[idx:idx + n].view_as(p))
        idx += n


def _flat_grad(loss, params, create_graph=False, retain_graph=None):
    grads = torch.autograd.grad(loss, params,
                                create_graph=create_graph,
                                retain_graph=retain_graph, allow_unused=True)
    out = []
    for g, p in zip(grads, params):
        out.append(torch.zeros_like(p).reshape(-1)
                   if g is None else g.reshape(-1))
    return torch.cat(out)


def _conjugate_gradient(Ax, b, iters=10, tol=1e-10):
    x = torch.zeros_like(b); r = b.clone(); p = b.clone()
    rr = r @ r
    for _ in range(iters):
        Ap = Ax(p)
        alpha = rr / (p @ Ap + 1e-8)
        x = x + alpha * p
        r = r - alpha * Ap
        new_rr = r @ r
        if new_rr < tol:
            break
        p = r + (new_rr / rr) * p
        rr = new_rr
    return x


class LocalAgentTRPO:
    """Shared-parameter TRPO across all n_players.

    Data is collected simultaneously from every agent's perspective on
    every environment step.
    """

    def __init__(self, in_dim: int, n_actions: int, hidden: int = 128,
                 v_lr: float = 3e-4, gamma: float = 0.99, lam: float = 0.95,
                 max_kl: float = 0.01, cg_iters: int = 5, cg_damping: float = 0.1,
                 line_search_steps: int = 6, v_epochs: int = 3,
                 minibatch_size: int = 256):
        # TRPO's Hessian-vector product needs double-backward, which
        # torch.compile+aot_autograd doesn't currently support. Keep the
        # local policy eager; still compile the value net.
        self.policy = MLPPolicy(in_dim, n_actions, hidden)
        self.value = _maybe_compile(MLPValue(in_dim, hidden))
        self.v_opt = torch.optim.Adam(self.value.parameters(), lr=v_lr)
        self.gamma = gamma; self.lam = lam
        self.max_kl = max_kl
        self.cg_iters = cg_iters; self.cg_damping = cg_damping
        self.line_search_steps = line_search_steps
        self.v_epochs = v_epochs
        self.minibatch_size = minibatch_size
        self.buffer = RolloutBuffer()
        self.n_actions = n_actions
        self.in_dim = in_dim
        self.last_kl = 0.0
        self.last_step_accepted = True
        self.last_delta = 0.0

    def act_vec(self, obs_batch: np.ndarray, deterministic=False):
        """obs_batch shape (n_players, in_dim); returns actions (n_players,) and values."""
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(obs_batch, dtype=np.float32))
            logits = self.policy(x)
            probs = F.softmax(logits, dim=-1)
            values = self.value(x).cpu().numpy()
        if deterministic:
            actions = torch.argmax(probs, dim=-1).cpu().numpy()
        else:
            actions = torch.distributions.Categorical(probs=probs).sample().cpu().numpy()
        return actions.astype(np.int64), values.astype(np.float32)

    def update(self, last_values):
        """last_values: array of shape (n_players,) — bootstrap for tail state."""
        if len(self.buffer) == 0:
            return {"surrogate": 0.0, "kl": 0.0, "value_loss": 0.0, "accepted": True}
        # The buffer interleaves agents: step t holds entries t*n .. t*n+n-1.
        # Each agent must get its own GAE pass along the time axis.
        n = len(last_values)
        T = len(self.buffer) // n
        rew = np.asarray(self.buffer.rewards, dtype=np.float32).reshape(T, n)
        val = np.asarray(self.buffer.values, dtype=np.float32).reshape(T, n)
        nonterm = 1.0 - np.asarray(self.buffer.dones, dtype=np.float32).reshape(T, n)
        adv = np.zeros((T, n), dtype=np.float32)
        last_gae = np.zeros(n, dtype=np.float32)
        next_v = np.asarray(last_values, dtype=np.float32)
        for t in reversed(range(T)):
            delta = rew[t] + self.gamma * next_v * nonterm[t] - val[t]
            last_gae = delta + self.gamma * self.lam * nonterm[t] * last_gae
            adv[t] = last_gae
            next_v = val[t]
        ret = (adv + val).reshape(-1)
        adv = adv.reshape(-1)
        obs_t, act_t, _ = self.buffer.tensors()
        adv_t = torch.from_numpy(adv); ret_t = torch.from_numpy(ret)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        with torch.no_grad():
            old_logits = self.policy(obs_t)
            old_dist = torch.distributions.Categorical(logits=old_logits)
            old_log_probs = old_dist.log_prob(act_t)

        policy_params = list(self.policy.parameters())

        # Surrogate objective and its gradient
        logits = self.policy(obs_t)
        dist = torch.distributions.Categorical(logits=logits)
        log_probs = dist.log_prob(act_t)
        surr = -(torch.exp(log_probs - old_log_probs) * adv_t).mean()
        g = -_flat_grad(surr, policy_params, retain_graph=True)

        def Fx(v):
            logits_cur = self.policy(obs_t)
            dist_cur = torch.distributions.Categorical(logits=logits_cur)
            kl = torch.distributions.kl_divergence(
                torch.distributions.Categorical(logits=old_logits.detach()),
                dist_cur).mean()
            kl_grad = _flat_grad(kl, policy_params, create_graph=True)
            gv = (kl_grad * v).sum()
            hv = _flat_grad(gv, policy_params, retain_graph=True)
            return hv + self.cg_damping * v

        step_dir = _conjugate_gradient(Fx, g, iters=self.cg_iters)
        shs = 0.5 * (step_dir * Fx(step_dir)).sum()
        step_size = torch.sqrt(self.max_kl / (shs.abs() + 1e-8))
        full_step = step_size * step_dir

        old_params = _flat_params(self.policy).clone()
        surr_old = surr.detach()
        accepted = False
        best_step = None
        for i in range(self.line_search_steps):
            step = (0.5 ** i) * full_step
            _set_flat_params(self.policy, old_params + step)
            with torch.no_grad():
                new_logits = self.policy(obs_t)
                new_dist = torch.distributions.Categorical(logits=new_logits)
                new_log_probs = new_dist.log_prob(act_t)
                new_surr = -(torch.exp(new_log_probs - old_log_probs) * adv_t).mean()
                new_kl = torch.distributions.kl_divergence(
                    torch.distributions.Categorical(logits=old_logits),
                    new_dist).mean()
            if new_surr < surr_old and new_kl < self.max_kl * 1.5:
                accepted = True
                best_step = step
                self.last_kl = float(new_kl.item())
                break
        if not accepted:
            _set_flat_params(self.policy, old_params)
            self.last_kl = 0.0
        self.last_step_accepted = accepted
        self.last_delta = 0.0 if best_step is None else float(best_step.norm().item())

        # Fit critic with MSE
        N = obs_t.shape[0]
        total_v = 0.0
        for _ in range(self.v_epochs):
            perm = torch.randperm(N)
            for start in range(0, N, self.minibatch_size):
                idx = perm[start:start + self.minibatch_size]
                v_pred = self.value(obs_t[idx])
                v_loss = F.mse_loss(v_pred, ret_t[idx])
                self.v_opt.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.value.parameters(), 1.0)
                self.v_opt.step()
                total_v += float(v_loss.item())

        self.buffer.clear()
        n_v_steps = max(1, self.v_epochs * (N // max(1, self.minibatch_size)))
        return {"surrogate": float(surr_old.item()),
                "kl": self.last_kl,
                "value_loss": total_v / n_v_steps,
                "accepted": accepted,
                "delta_norm": self.last_delta}
