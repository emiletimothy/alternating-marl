#!/usr/bin/env bash
# Alternating-MARL k-sweep on LBF (baselines excluded).
# Parallel dispatch via xargs -P; each worker single-threaded torch.
set -euo pipefail

TOTAL_STEPS="${TOTAL_STEPS:-500000}"
ENV_ID="${ENV_ID:-Foraging-15x15-8p-4f-v3}"
SEEDS="${SEEDS:-0 1 2 3 4}"
K_VALUES="${K_VALUES:-1 2 3 4 5 6 7 8 9 10 11 12}"
HIDDEN="${HIDDEN:-128}"
LOG_ROOT="${LOG_ROOT:-./results}"
PARALLEL="${PARALLEL:-6}"
PY=./venv/bin/python

mkdir -p "$LOG_ROOT/alternating" "$LOG_ROOT/logs"

echo "===================================================================="
echo " Alternating-MARL k-sweep: env=$ENV_ID  budget=$TOTAL_STEPS"
echo "   seeds=[$SEEDS]  k=[$K_VALUES]  parallel=$PARALLEL"
echo "===================================================================="

QUEUE_FILE="$(mktemp -t lbf_alt_queue.XXXXXX)"
trap 'rm -f "$QUEUE_FILE"' EXIT

for k in $K_VALUES; do
  for seed in $SEEDS; do
    label="alt_k${k}_s${seed}"
    echo "$label|$PY scripts/lbf_benchmark/alternating.py --env_id $ENV_ID --k $k --seed $seed --total_env_steps $TOTAL_STEPS --hidden $HIDDEN --tag alternating --log_dir $LOG_ROOT/alternating" >> "$QUEUE_FILE"
  done
done

n_runs=$(wc -l < "$QUEUE_FILE" | tr -d ' ')
echo "Enqueued $n_runs runs. Dispatching with PARALLEL=$PARALLEL workers."
echo ""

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
echo ">>> Generating figures"
$PY scripts/lbf_benchmark/plot_alt.py

echo ""
echo "Done. Figures + summary in $LOG_ROOT/figures_alt/"
