"""
Dispatcher (PPO) and shared local policy (TRPO) for the hierarchical
RWARE adaptation.

Identical architecture to the LBF benchmark's `agents.py` (2-layer 128
tanh MLP), with one addition: `update()` now returns an estimated
**unilateral-improvement gap** — the phase's expected performance change
from the just-completed one-sided update — used as an approach-to-Nash
diagnostic.

Unilateral improvement gap definition
-------------------------------------
After the G-phase update (dispatcher moves, locals fixed), the gap is

    gap_g ≈ E_{(s, a) ~ π_g^old}[ (π_g^new(a|s)/π_g^old(a|s) - 1) · A_g(s, a) ]

which is the CPI/PPO surrogate improvement estimator. Symmetrically for
the L-phase over locals. At Nash equilibrium of the alternating-BR
dynamics both gaps go to zero (unilateral deviations no longer improve).

This is a per-outer-iteration scalar; average over training iterations
gives a summary shown in the k-sweep plots.
"""
from __future__ import annotations

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


_COMPILE_ENABLED = os.environ.get("AGENTS_NO_COMPILE", "0") != "1"

try:
    import torch._functorch.config as _functorch_config
    _functorch_config.donated_buffer = False
except Exception:
    pass


def _maybe_compile(module: nn.Module) -> nn.Module:
    if not _COMPILE_ENABLED or not hasattr(torch, "compile"):
        return module
    try:
        return torch.compile(module, dynamic=True)
    except Exception:
        return module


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


def num_params(*modules):
    return sum(p.numel() for m in modules for p in m.parameters())


class RolloutBuffer:
    def __init__(self):
        self.obs, self.actions, self.rewards, self.dones, self.values = [], [], [], [], []
    def add(self, o, a, r, d, v):
        self.obs.append(np.asarray(o, dtype=np.float32))
        self.actions.append(int(a))
        self.rewards.append(float(r))
        self.dones.append(bool(d))
        self.values.append(float(v))
    def gae(self, gamma, lam, last_value):
        T = len(self.rewards)
        adv = np.zeros(T, dtype=np.float32); last_gae = 0.0
        for t in reversed(range(T)):
            next_v = last_value if t == T - 1 else self.values[t + 1]
            nonterm = 1.0 - float(self.dones[t])
            delta = self.rewards[t] + gamma * next_v * nonterm - self.values[t]
            last_gae = delta + gamma * lam * nonterm * last_gae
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
    def __len__(self): return len(self.obs)


# ---------------------------------------------------------------------------
# Dispatcher (PPO)
# ---------------------------------------------------------------------------
class DispatcherAgent:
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
            return {"policy_loss": 0.0, "value_loss": 0.0, "kl": 0.0, "gap": 0.0}
        adv, ret = self.buffer.gae(self.gamma, self.lam, last_value)
        obs_t, act_t, _ = self.buffer.tensors()
        adv_t = torch.from_numpy(adv); ret_t = torch.from_numpy(ret)
        adv_raw = adv_t.clone()  # for gap estimate (un-normalised)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        with torch.no_grad():
            old_logits = self.policy(obs_t)
            old_log_probs = torch.distributions.Categorical(logits=old_logits).log_prob(act_t)

        N = obs_t.shape[0]
        total_pol, total_val = 0.0, 0.0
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
                self.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.policy.parameters()) + list(self.value.parameters()), 1.0)
                self.opt.step()
                total_pol += float(pol_loss.item())
                total_val += float(val_loss.item())

        with torch.no_grad():
            new_logits = self.policy(obs_t)
            new_log_probs = torch.distributions.Categorical(logits=new_logits).log_prob(act_t)
            kl = float((old_log_probs - new_log_probs).mean().item())
            new_ratio = torch.exp(new_log_probs - old_log_probs)
            # Unilateral gap: importance-sampled advantage of new policy
            # against old (in un-normalised advantage units).
            gap = float(((new_ratio - 1.0) * adv_raw).mean().item())

        self.buffer.clear()
        n_steps = max(1, self.n_epochs * (N // max(1, self.minibatch_size)))
        return {"policy_loss": total_pol / n_steps,
                "value_loss": total_val / n_steps,
                "kl": kl, "gap": gap}


# ---------------------------------------------------------------------------
# Local shared TRPO
# ---------------------------------------------------------------------------
def _flat_params(module):
    return torch.cat([p.data.reshape(-1) for p in module.parameters()])


def _set_flat_params(module, flat):
    idx = 0
    for p in module.parameters():
        n = p.numel(); p.data.copy_(flat[idx:idx + n].view_as(p)); idx += n


def _flat_grad(loss, params, create_graph=False, retain_graph=None):
    grads = torch.autograd.grad(loss, params,
                                create_graph=create_graph,
                                retain_graph=retain_graph, allow_unused=True)
    out = []
    for g, p in zip(grads, params):
        out.append(torch.zeros_like(p).reshape(-1) if g is None else g.reshape(-1))
    return torch.cat(out)


def _conjugate_gradient(Ax, b, iters=10, tol=1e-10):
    x = torch.zeros_like(b); r = b.clone(); p = b.clone(); rr = r @ r
    for _ in range(iters):
        Ap = Ax(p); alpha = rr / (p @ Ap + 1e-8)
        x = x + alpha * p; r = r - alpha * Ap
        new_rr = r @ r
        if new_rr < tol: break
        p = r + (new_rr / rr) * p; rr = new_rr
    return x


class LocalAgentTRPO:
    def __init__(self, in_dim: int, n_actions: int, hidden: int = 128,
                 v_lr: float = 3e-4, gamma: float = 0.99, lam: float = 0.95,
                 max_kl: float = 0.01, cg_iters: int = 5, cg_damping: float = 0.1,
                 line_search_steps: int = 6, v_epochs: int = 3,
                 minibatch_size: int = 256):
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

    def act_vec(self, obs_batch, deterministic=False):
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
        if len(self.buffer) == 0:
            return {"surrogate": 0.0, "kl": 0.0, "value_loss": 0.0,
                    "accepted": True, "gap": 0.0, "delta_norm": 0.0}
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
        adv_raw = adv_t.clone()
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        with torch.no_grad():
            old_logits = self.policy(obs_t)
            old_dist = torch.distributions.Categorical(logits=old_logits)
            old_log_probs = old_dist.log_prob(act_t)
        policy_params = list(self.policy.parameters())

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
        accepted = False; best_step = None; last_kl_val = 0.0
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
                accepted = True; best_step = step
                last_kl_val = float(new_kl.item())
                break
        if not accepted:
            _set_flat_params(self.policy, old_params)

        # Unilateral gap in un-normalised advantage units.
        with torch.no_grad():
            fin_logits = self.policy(obs_t)
            fin_log_probs = torch.distributions.Categorical(logits=fin_logits).log_prob(act_t)
            new_ratio = torch.exp(fin_log_probs - old_log_probs)
            gap = float(((new_ratio - 1.0) * adv_raw).mean().item())

        # Fit critic
        N = obs_t.shape[0]; total_v = 0.0
        for _ in range(self.v_epochs):
            perm = torch.randperm(N)
            for start in range(0, N, self.minibatch_size):
                idx = perm[start:start + self.minibatch_size]
                v_pred = self.value(obs_t[idx])
                v_loss = F.mse_loss(v_pred, ret_t[idx])
                self.v_opt.zero_grad(); v_loss.backward()
                nn.utils.clip_grad_norm_(self.value.parameters(), 1.0)
                self.v_opt.step()
                total_v += float(v_loss.item())

        self.buffer.clear()
        n_v_steps = max(1, self.v_epochs * (N // max(1, self.minibatch_size)))
        return {"surrogate": float(surr_old.item()),
                "kl": last_kl_val,
                "value_loss": total_v / n_v_steps,
                "accepted": accepted,
                "delta_norm": 0.0 if best_step is None else float(best_step.norm().item()),
                "gap": gap}
