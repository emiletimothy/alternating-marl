# LBF benchmark: Alternating-MARL vs IPPO / MAPPO / QMIX

Publication-grade comparison of alternating best-response Nash-mean-field
MARL against three standard cooperative-MARL baselines on
**Level-Based Foraging** (`Foraging-15x15-8p-4f-v3`, 8 agents, 4 food items).

## Why LBF and not RWARE / EPyMARL

RWARE has no natural "global agent + local agents" hierarchy that matches
the paper's problem template. LBF admits a clean dispatcher-assigns-target
mapping while remaining a standard EPyMARL benchmark task.

EPyMARL itself is unmaintained and uses the deprecated `gym < 0.26` API,
which conflicts with `gymnasium >= 1.0`. To guarantee the
"matched environment-step and network-capacity budgets" claim, all four
algorithms are implemented **in this repo** on top of the same LBF env,
with identical 2-layer 128-hidden tanh MLPs, identical env-step accounting,
and identical evaluation protocol.

## Matched-budget details

| Component | All algorithms |
|---|---|
| MLP width × depth | 128 × 2, tanh activation |
| Optimizer | Adam |
| Env-step budget | 500k (default; configurable via `TOTAL_STEPS`) |
| Eval | 10 episodes (alternating-MARL samples its actions) every 20k env steps, horizon 50 |
| Seeds | 5 independent (0..4) |
| Discount γ | 0.99 |
| **Per-agent observability** | **each agent sees at most k−1 other teammates per step** — enforced identically for alternating locals, IPPO agents, MAPPO actors, and QMIX per-agent Q-nets |

### Matched observability

To make the k-sweep a meaningful *communication-budget* comparison rather
than a handicap for alternating-MARL, every algorithm's per-agent
observation is passed through the same mask: only k−1 randomly-chosen
teammate slots are visible, the rest are set to the LBF unseen-sentinel
value (`-1`). See `mask_teammate_obs` in `baselines_common.py`.

This creates a matched, per-agent perception budget across all four
algorithms. On top of that:

- **Alternating dispatcher** additionally observes a k-agent
  histogram summary (its designed inductive bias for partial team
  observability).
- **MAPPO's centralised critic / QMIX's mixer** additionally observes
  the concatenation of all agents' obs (their designed inductive bias).

The **coordinator communication cost** (bandwidth used by any
centralised component, plotted separately) is:

| Algo | Coordinator comm cost (bits/step) |
|---|---|
| IPPO | 0 (no coordinator) |
| Alternating dispatcher | `k · ⌈log₂(G²)⌉` |
| MAPPO / QMIX central | `n · ⌈log₂(G²)⌉` |

| Algorithm | Actor updates | Critic / value | Extra |
|---|---|---|---|
| Alternating (this repo) | PPO for dispatcher; **TRPO** for shared local policy | Per-agent MLP value + centralised dispatcher value | k-subsample histogram; per-agent progress shaping annealed to 0 |
| IPPO | PPO, shared params | Per-agent MLP | Fully decentralised |
| MAPPO | PPO, shared params | **Centralised** MLP over concat(obs_i) | Standard CTDE |
| QMIX | Off-policy DQN, shared params | Monotonic mixer over global state | Replay 200k, target sync every 2k, ε-greedy 1.0→0.05 |

## Files

- `env_adapter.py` — hierarchical wrapper of LBF for alternating-MARL.
- `agents.py` — dispatcher (PPO) + shared local (TRPO) networks.
- `alternating.py` — env-step-budgeted alternating BR training loop.
- `baselines_common.py` — shared LBF env wrapper, network primitives, eval.
- `baselines_ppo.py` — IPPO + MAPPO (share code, differ only in critic input).
- `baselines_qmix.py` — QMIX with monotonic mixer.
- `aggregate.py` — loads all `*.json` run logs, produces `aggregated.pkl`.
- `plot.py` — all figures + `summary_table.csv`.
- `run_all.sh` — end-to-end overnight launcher.

## How to run

```bash
# From repo root
pip install -r requirements.txt
bash scripts/lbf_benchmark/run_all.sh
```

Environment variables to override defaults:
```bash
TOTAL_STEPS=1000000 SEEDS="0 1 2" K_VALUES="1 4 8" \
  bash scripts/lbf_benchmark/run_all.sh
```

Estimated wall-clock on modern laptop CPU (single-threaded):
- Alternating: ~10 min per (k, seed) at 500k steps
- IPPO / MAPPO: ~5 min per seed
- QMIX: ~15 min per seed

Full default sweep (6 k values × 5 seeds alternating + 3 baselines × 5 seeds)
is ~7 hours end-to-end.

## Outputs

After `run_all.sh` finishes, `./results/figures/` contains:

| File | Metric |
|---|---|
| `return_vs_steps.png` | team return vs env interactions (mean ± std) |
| `completion_vs_steps.png` | task-completion rate vs env interactions |
| `auc_bar.png` | area under learning curve per algo |
| `steps_to_threshold.png` | env steps to reach 50% / 80% of best final return |
| `wallclock_bar.png` | total wall-clock training time per run |
| `seed_variability.png` | final-performance IQM ± 95% bootstrap CI over seeds |
| `alt_stability.png` | alternating updates: mean KL, |Δθ|, TRPO accept rate |
| `return_vs_k.png` | alternating final return vs k (with baseline references) |
| `comm_vs_k.png` | dispatcher communication cost (bits/step) vs k |
| `summary_table.csv` | all numeric metrics per (algo, k) |

## Reproducing individual runs

```bash
# Alternating, k=4, seed 0, 500k env steps
python scripts/lbf_benchmark/alternating.py --k 4 --seed 0 --total_env_steps 500000

# IPPO baseline seed 0
python scripts/lbf_benchmark/baselines_ppo.py --algo ippo --seed 0

# MAPPO baseline seed 0
python scripts/lbf_benchmark/baselines_ppo.py --algo mappo --seed 0

# QMIX baseline seed 0
python scripts/lbf_benchmark/baselines_qmix.py --seed 0
```

## Notes on fairness

- **Env-step accounting**: every algorithm's outer loop counts a single
  underlying `env.step()` as one env step. Alternating-MARL's G-phase and
  L-phase share the same counter, so the algorithm gets no "free" env
  interactions from having two phases.
- **Capacity**: dispatcher (input dim `2 * n_food + n_regions`) and local
  actor (input dim `d_lbf + 3`) each have 2×128-hidden MLPs, matching each
  baseline actor/critic exactly.
- **Reward for comparison**: `plot.py` uses raw team return (`env_reward`),
  not the shaped local reward. Progress shaping in alternating-MARL
  is linearly annealed to zero over training so final policies are
  evaluated identically.
- **Communication cost**: bits/step for baselines is implicitly
  `n_players × log2(grid²)` (they observe every agent); the plot shows
  only the alternating dispatcher's k-subsample cost, with baselines as
  the horizontal upper reference.
