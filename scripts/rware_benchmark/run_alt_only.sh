#!/usr/bin/env bash
# Alternating-MARL-only sweep on RWARE for quick iteration.
#
# Defaults: rware-tiny-4ag-easy-v2, 1M env steps, 3 seeds × K={1,2,4}.
# Override via env vars: ENV_ID, TOTAL_STEPS, SEEDS, K_VALUES, PARALLEL, LOG_ROOT.
set -euo pipefail

TOTAL_STEPS="${TOTAL_STEPS:-1000000}"
ENV_ID="${ENV_ID:-rware-tiny-4ag-easy-v2}"
SEEDS="${SEEDS:-0 1 2}"
K_VALUES="${K_VALUES:-1 2 4}"
HIDDEN="${HIDDEN:-128}"
LOG_ROOT="${LOG_ROOT:-./results_rware_alt}"
PARALLEL="${PARALLEL:-4}"
PY=./venv/bin/python

mkdir -p "$LOG_ROOT/alternating" "$LOG_ROOT/figures" "$LOG_ROOT/logs"

echo "===================================================================="
echo " RWARE alternating-only sweep: env=$ENV_ID  budget=$TOTAL_STEPS"
echo "   seeds=[$SEEDS]  k=[$K_VALUES]  parallel=$PARALLEL"
echo "===================================================================="

QUEUE_FILE="$(mktemp -t rware_alt_queue.XXXXXX)"
trap 'rm -f "$QUEUE_FILE"' EXIT

for k in $K_VALUES; do
  for seed in $SEEDS; do
    label="alt_k${k}_s${seed}"
    echo "$label|$PY scripts/rware_benchmark/alternating.py --env_id $ENV_ID --k $k --seed $seed --total_env_steps $TOTAL_STEPS --hidden $HIDDEN --tag alternating --log_dir $LOG_ROOT/alternating" >> "$QUEUE_FILE"
  done
done

n_runs=$(wc -l < "$QUEUE_FILE" | tr -d ' ')
echo "Enqueued $n_runs runs. Dispatching with PARALLEL=$PARALLEL workers."

export PY LOG_ROOT
run_one() {
  local line="$1"; local label="${line%%|*}"; local cmd="${line#*|}"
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

echo ""; echo ">>> Aggregating results"
$PY scripts/rware_benchmark/aggregate.py \
    --dirs "$LOG_ROOT/alternating" \
    --out "$LOG_ROOT/aggregated.pkl"

echo ""; echo ">>> Generating figures + tables"
$PY scripts/rware_benchmark/plot.py \
    --agg "$LOG_ROOT/aggregated.pkl" \
    --out_dir "$LOG_ROOT/figures"

echo ""
echo "Done. Figures + summary_table.{csv,md} in $LOG_ROOT/figures"
echo "Per-run stdout/stderr in $LOG_ROOT/logs"
