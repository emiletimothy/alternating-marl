#!/usr/bin/env bash
# Overnight RWARE benchmark: Alternating-MARL (k-sweep) vs IPPO / MAPPO / QMIX.
# Same matched-budget protocol as the LBF benchmark:
#   - identical env, MLP arch (128x2 tanh), env-step budget, seeds
#   - identical per-agent k-coordination-summary across all four algorithms
#
# Env: rware-small-16ag-v2 (16 homogeneous robots, 20x10 warehouse, 2 goals).
# k values sweep over {1,2,4,8,16,32}. k > n_agents (=16) triggers with-
# replacement sampling for the dispatcher — the same convention used for LBF.
#
# Usage:
#   bash scripts/rware_benchmark/run_all.sh                          # defaults
#   PARALLEL=6 SEEDS="0 1 2 3 4" K_VALUES="1 4 8" \
#     bash scripts/rware_benchmark/run_all.sh
set -euo pipefail

TOTAL_STEPS="${TOTAL_STEPS:-2000000}"
ENV_ID="${ENV_ID:-rware-small-16ag-v2}"
SEEDS="${SEEDS:-0 1 2 3 4}"
K_VALUES="${K_VALUES:-1 2 4 8 16 32}"
HIDDEN="${HIDDEN:-128}"
LOG_ROOT="${LOG_ROOT:-./results_rware}"
PARALLEL="${PARALLEL:-4}"
PY=./venv/bin/python

mkdir -p "$LOG_ROOT/alternating" "$LOG_ROOT/baselines" "$LOG_ROOT/figures" "$LOG_ROOT/logs"

echo "===================================================================="
echo " RWARE benchmark: env=$ENV_ID  budget=$TOTAL_STEPS"
echo "   seeds=[$SEEDS]  k=[$K_VALUES]  parallel=$PARALLEL"
echo "===================================================================="

QUEUE_FILE="$(mktemp -t rware_queue.XXXXXX)"
trap 'rm -f "$QUEUE_FILE"' EXIT

for k in $K_VALUES; do
  for seed in $SEEDS; do
    label="alt_k${k}_s${seed}"
    echo "$label|$PY scripts/rware_benchmark/alternating.py --env_id $ENV_ID --k $k --seed $seed --total_env_steps $TOTAL_STEPS --hidden $HIDDEN --tag alternating --log_dir $LOG_ROOT/alternating" >> "$QUEUE_FILE"
  done
done

for algo in ippo mappo; do
  for k in $K_VALUES; do
    for seed in $SEEDS; do
      label="${algo}_k${k}_s${seed}"
      echo "$label|$PY scripts/rware_benchmark/baselines_ppo.py --algo $algo --env_id $ENV_ID --k $k --seed $seed --total_env_steps $TOTAL_STEPS --hidden $HIDDEN --log_dir $LOG_ROOT/baselines" >> "$QUEUE_FILE"
    done
  done
done

for k in $K_VALUES; do
  for seed in $SEEDS; do
    label="qmix_k${k}_s${seed}"
    echo "$label|$PY scripts/rware_benchmark/baselines_qmix.py --env_id $ENV_ID --k $k --seed $seed --total_env_steps $TOTAL_STEPS --hidden $HIDDEN --log_dir $LOG_ROOT/baselines" >> "$QUEUE_FILE"
  done
done

n_runs=$(wc -l < "$QUEUE_FILE" | tr -d ' ')
echo "Enqueued $n_runs runs. Dispatching with PARALLEL=$PARALLEL workers."

export PY LOG_ROOT
run_one() {
  local line="$1"
  local label="${line%%|*}"
  local cmd="${line#*|}"
  local log="$LOG_ROOT/logs/${label}.log"
  echo "[start] $label"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    bash -c "$cmd" > "$log" 2>&1
  local status=$?
  if [ $status -eq 0 ]; then
    echo "[done ] $label   (tail: $(tail -1 "$log" 2>/dev/null | cut -c1-80))"
  else
    echo "[FAIL ] $label   (exit=$status, see $log)"
  fi
  return $status
}
export -f run_one

tr '\n' '\0' < "$QUEUE_FILE" | xargs -0 -n 1 -P "$PARALLEL" -I {} bash -c 'run_one "$@"' _ {}

echo ""
echo ">>> Aggregating results"
$PY scripts/rware_benchmark/aggregate.py \
    --dirs "$LOG_ROOT/alternating" "$LOG_ROOT/baselines" \
    --out "$LOG_ROOT/aggregated.pkl"

echo ""
echo ">>> Generating figures + tables"
$PY scripts/rware_benchmark/plot.py \
    --agg "$LOG_ROOT/aggregated.pkl" \
    --out_dir "$LOG_ROOT/figures"

echo ""
echo "Done. Figures + summary_table.{csv,md} in $LOG_ROOT/figures"
echo "Per-run stdout/stderr in $LOG_ROOT/logs"
