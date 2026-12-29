#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/root/DYsemGKT
DATA=data/processed/xes3g5m_itemcold_api
LOGDIR=outputs/experiments/logs
QUEUE_LOG=$ROOT/$LOGDIR/xes3g5m_itemcold_queue.log
cd "$ROOT"
exec >> "$QUEUE_LOG" 2>&1
echo "[$(date -Is)] queue started"
wait_existing() {
  local out=$1
  echo "[$(date -Is)] waiting for $out"
  while pgrep -f -- "--output-dir $out" >/dev/null; do sleep 60; done
  test -f "$out/metrics.json"
  echo "[$(date -Is)] completed $out"
}
run_experiment() {
  local mode=$1
  local out=$2
  local log=$3
  echo "[$(date -Is)] starting mode=$mode out=$out"
  .venv/bin/dysemkt train --data-dir "$DATA" --output-dir "$out" --split cold --history-scope train --feature-mode "$mode" --retrieval hybrid --d-model 128 --history-length 40 --batch-size 8192 --learning-rate 3e-4 --weight-decay 1e-4 --epochs 30 --patience 5 --device cuda --seed 42 --num-workers 8 > "$log" 2>&1
  test -f "$out/metrics.json"
  echo "[$(date -Is)] completed mode=$mode"
}
wait_existing outputs/experiments/xes3g5m_id_hybrid_itemcold_s42
run_experiment semantic outputs/experiments/xes3g5m_semantic_hybrid_itemcold_s42 "$LOGDIR/xes3g5m_semantic_hybrid_itemcold_s42.log"
run_experiment hybrid outputs/experiments/xes3g5m_feature_hybrid_itemcold_s42 "$LOGDIR/xes3g5m_feature_hybrid_itemcold_s42.log"
echo "[$(date -Is)] queue completed"
