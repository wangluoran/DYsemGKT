#!/bin/bash
# 经典 KT 基线批量跑：cold split，seed 42，与 RDSGKT 同划分
set -u
cd /root/DYsemGKT/DyGKT_classic || exit 1
ulimit -n 65536
PY=/root/miniconda3/bin/python
OUT=/root/DYsemGKT/outputs/classic_baselines
LOG=$OUT/logs
mkdir -p "$LOG"
PROGRESS=$OUT/progress.txt

MODELS="${MODELS:-DKT AKT DIMKT QIKT}"
DATASETS="${DATASETS:-dbe_kt2_cold moocradar_cold}"
EPOCHS="${EPOCHS:-30}"
PATIENCE="${PATIENCE:-12}"
BATCH="${BATCH:-2000}"
NEIGHBORS="${NEIGHBORS:-50}"

# 从 "average test roc_auc, 0.5665 ± nan" 里提取第一个浮点数
extract_metric () {
  local file="$1" key="$2"
  grep "average ${key}" "$file" 2>/dev/null | tail -1 \
    | sed -n 's/.*, *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p'
}

echo "=== start $(date '+%F %T') models=$MODELS datasets=$DATASETS ===" | tee -a "$PROGRESS"

for ds in $DATASETS; do
  for m in $MODELS; do
    tag="${ds}__${m}"
    log="$LOG/${tag}.log"

    if grep -q "average test roc_auc" "$log" 2>/dev/null; then
      echo "SKIP $tag (已完成)" | tee -a "$PROGRESS"
      continue
    fi

    echo "START $tag $(date '+%H:%M:%S')" | tee -a "$PROGRESS"
    timeout 14400 $PY train_link_classification.py \
      --dataset_name "$ds" \
      --model_name "$m" \
      --num_neighbors "$NEIGHBORS" \
      --num_runs 1 \
      --num_epochs "$EPOCHS" \
      --patience "$PATIENCE" --test_interval_epochs 1 \
      --batch_size "$BATCH" \
      --gpu 0 > "$log" 2>&1

    auc=$(extract_metric "$log" "test roc_auc")
    ap=$(extract_metric "$log" "test average_precision")

    if [ -n "$auc" ]; then
      echo "DONE $tag test_auc=$auc test_ap=${ap:-NA} $(date '+%H:%M:%S')" | tee -a "$PROGRESS"
    else
      echo "FAIL $tag $(date '+%H:%M:%S')" | tee -a "$PROGRESS"
      grep -E "Error|error|Traceback" "$log" | tail -3 | sed 's/^/    /' | tee -a "$PROGRESS"
    fi
  done
done

echo "=== all done $(date '+%F %T') ===" | tee -a "$PROGRESS"
