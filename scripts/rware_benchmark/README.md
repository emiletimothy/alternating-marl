# RWARE benchmark: Alternating-MARL vs IPPO / MAPPO / QMIX

Publication-grade comparison of alternating best-response Nash-mean-field
MARL against the three standard cooperative-MARL baselines from EPyMARL on
**RWARE — Robotic Warehouse** (`rware-small-16ag-v2`, 16 homogeneous
robots, 20 × 10 warehouse grid, 2 workstations).

## Why RWARE needs a coordinator layer

RWARE ships as a flat decentralised MARL task with no natural global
controller: N homogeneous robots pick up requested shelves and deliver
them to workstations. It does not match the paper's
"one global controller + homogeneous local population" template out of
the box.

We inject a coordinator layer whose action every environment step is a
broadcast **priority target**, chosen from a menu of

    { currently-requested shelves } ∪ { workstations } ∪ { warehouse-region centroids }

The dispatcher observes only k (with-replacement when k > n) sampled
robot positions summarised as a coarse region histogram; the homogeneous
robots run a shared local policy consuming the raw RWARE per-agent obs
plus the dispatcher-broadcast target offset. This preserves the
alternating best-response structure while adapting cleanly to RWARE's
mechanics.

See `env_adapter.py` for the exact obs/action layout and
`baselines_common.py` for the matched k-coordination-summary that all four
algorithms consume.

## Dependencies

`rware` 2.0.0 is native `gymnasium` and coexists cleanly with the repo's
existing stack — no gym<0.26 compatibility layer required. Install via:

```bash
pip install -r requirements.txt      # adds `rware>=2.0.0`
```

## Matched-budget details

| Component | All algorithms |
|---|---|
| MLP width × depth | 128 × 2, tanh activation |
| Optimizer | Adam |
| Env-step budget | 2M (default; configurable via `TOTAL_STEPS`) — RWARE deliveries are sparse; the SEED / QMIX / MAPPO / IPPO papers use **20–40M steps**. For quick demos use `rware-tiny-*-easy-v2` variants + shorter budgets. |
| Eval | 5 episodes (alternating-MARL samples its actions) every 20k env steps, horizon 500 |
| Seeds | 5 independent (0..4) by default, up to 10 recommended for tight CIs |
| Discount γ | 0.99 |
| **Per-agent coordination budget** | **each agent's obs is augmented with a k-agent region-histogram summary** — identical across alternating locals, IPPO agents, MAPPO actors, and QMIX per-agent Q-nets |

### Matched coordination budget

Unlike LBF (where per-agent obs already contains all teammates and k
masks which teammates are visible), in RWARE the per-agent sensor obs is
already local (3 × 3 window). We therefore instead **augment** each
agent's obs with a k-agent region-histogram summary — an identical
per-step coordination signal budget across all four algorithms:

- **IPPO** actor sees: raw rware obs ++ k-agent hist ++ request-queue hist.
- **MAPPO / QMIX** same actor obs; centralised critic / mixer additionally
  observes the full n-agent state (their designed inductive bias).
- **Alternating dispatcher** observes only the k-agent histogram (its
  designed inductive bias for partial team observability); locals
  observe raw rware obs ++ dispatcher-broadcast target offset.

The **coordinator communication cost** (bandwidth of any centralised
component, plotted separately) is:

| Algo | Coordinator comm cost (bits/step) |
|---|---|
| IPPO | 0 (no coordinator) |
| Alternating dispatcher | `k · ⌈log₂(H · W)⌉` |
| MAPPO / QMIX central | `n · ⌈log₂(H · W)⌉` |

| Algorithm | Actor updates | Critic / value | Extra |
|---|---|---|---|
| Alternating (this repo) | PPO for dispatcher; **TRPO** for shared local policy | Per-agent MLP value + dispatcher value | k-subsample histogram; per-agent progress shaping annealed to 0 |
| IPPO | PPO, shared params | Per-agent MLP | Fully decentralised |
| MAPPO | PPO, shared params | **Centralised** MLP over concat(obs_i) | Standard CTDE |
| QMIX | Off-policy DQN, shared params | Monotonic mixer over global state | Replay 200k, target sync every 2k, ε-greedy 1.0 → 0.05 |

## New metrics (vs the LBF benchmark)

**Unilateral-improvement gap** — logged every outer iteration of the
alternating BR loop:

    gap_φ ≈ E[(π_φ_new(a|s) / π_φ_old(a|s) - 1) · A_φ(s,a)]

for φ ∈ {dispatcher (G-phase), locals (L-phase)}. Both should trend to
zero at the Nash equilibrium of the alternating BR dynamics.

**Error vs k relative to largest-k reference** — for a fixed env-step
budget, `err(k) = |R(k_max) - R(k)|` plotted on a log-log axis, showing
the sample-complexity / observability trade-off.

## Files

- `env_adapter.py` — hierarchical RWARE wrapper (dispatcher + locals).
- `baselines_common.py` — RWARE env wrapper with k-histogram augmentation
  + matched MLP primitives.
- `agents.py` — dispatcher (PPO) + shared local (TRPO) networks. Now
  returns unilateral-improvement-gap estimates from every `update()`.
- `alternating.py` — env-step-budgeted alternating BR training loop.
- `baselines_ppo.py` — IPPO + MAPPO.
- `baselines_qmix.py` — QMIX with monotonic mixer.
- `aggregate.py` — loads all `*.json` run logs → aggregated pickle.
- `plot.py` — all figures + `summary_table.{csv,md}`.
- `run_all.sh` — end-to-end overnight launcher.

## How to run

```bash
# From repo root
pip install -r requirements.txt
bash scripts/rware_benchmark/run_all.sh
```

Environment variables to override defaults:

```bash
TOTAL_STEPS=1000000 SEEDS="0 1 2 3 4 5 6 7 8 9" K_VALUES="1 2 4 8 16 32" \
  bash scripts/rware_benchmark/run_all.sh
```

Estimated wall-clock on modern laptop CPU (single-threaded per worker,
PARALLEL=4):

- Alternating: ~15 min per (k, seed) at 500k steps.
- IPPO: ~10 min per seed. MAPPO: ~25 min (centralised critic is wider).
- QMIX: ~20 min per seed.

Full default sweep (6 k values × 5 seeds × 4 algorithms) is ~9–10 h
end-to-end. Reduce `TOTAL_STEPS` or `PARALLEL` if constrained.

## Outputs

After `run_all.sh` finishes, `./results_rware/figures/` contains:

| File | Metric |
|---|---|
| `return_vs_steps.png` | team return vs env interactions (mean ± std) |
| `deliveries_vs_steps.png` | successful deliveries per eval-episode vs env interactions |
| `auc_bar.png` | area under learning curve per (algo, k) |
| `steps_to_threshold.png` | env steps to reach 50% / 80% of best final return |
| `wallclock_bar.png` | total wall-clock training time per (algo, k) |
| `seed_variability.png` | final-return IQM ± 95% bootstrap CI over seeds |
| `alt_stability.png` | alternating updates: mean KL, |Δθ|, TRPO accept rate |
| `return_vs_k.png` | final return vs k (log-x) with all baselines overlaid |
| `comm_vs_k.png` | coordinator communication cost (bits/step) vs k |
| `unilateral_gaps_vs_k.png` | dispatcher & local unilateral-improvement gaps vs k |
| `error_vs_k_loglog.png` | `\|R(k_max) - R(k)\|` vs k on log-log axes |
| `summary_table.md` | markdown summary tables (final return + CIs, steps- and wall-clock-to-return, unilateral gaps) |
| `summary_table.csv` | csv equivalent |

## Reproducing individual runs

```bash
# Alternating, k=4, seed 0, 500k env steps
python scripts/rware_benchmark/alternating.py --k 4 --seed 0 --total_env_steps 500000

# IPPO baseline seed 0
python scripts/rware_benchmark/baselines_ppo.py --algo ippo --k 4 --seed 0

# MAPPO baseline seed 0
python scripts/rware_benchmark/baselines_ppo.py --algo mappo --k 4 --seed 0

# QMIX baseline seed 0
python scripts/rware_benchmark/baselines_qmix.py --k 4 --seed 0
```

## Notes on fairness

- **Env-step accounting**: every algorithm's outer loop counts a single
  underlying `env.step()` on the wrapped `rware-*` env as one env step.
  Alternating-MARL's G-phase and L-phase share the same counter, so it
  gets no "free" env interactions from having two phases.
- **Capacity**: dispatcher and local actor each have 2 × 128-hidden MLPs,
  matching each baseline actor exactly.
- **Reward for comparison**: raw team return (`env_reward` = sum of rware
  per-agent rewards, +1 per successful delivery). Progress shaping in
  alternating-MARL is linearly annealed to zero so final policies are
  evaluated identically.
- **Communication cost**: bits/step for MAPPO/QMIX is `n · log2(H·W)`
  (their centralised component observes every robot); alternating
  dispatcher's is `k · log2(H·W)`; IPPO is 0.
- **k = 32 > n_agents = 16**: dispatcher subsampling switches to
  with-replacement (same convention as LBF), i.e. the dispatcher takes
  multiple looks at the same population — a natural extension of the
  mean-field estimator.
