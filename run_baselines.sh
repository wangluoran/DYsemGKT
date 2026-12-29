#!/bin/bash
# 经典 KT 基线队列（v2 干净数据）  DKT/xes3g5m_cold 已单独启动，这里从 AKT 开始
cd /root/DYsemGKT/DyGKT_classic || exit 1
ulimit -n 65536
PY=/root/miniconda3/bin/python
LOG=/root/DYsemGKT/outputs/classic_baselines/logs
PROG=/root/DYsemGKT/outputs/classic_baselines/progress_v2.txt
mkdir -p "$LOG"

extract () { grep "average ${2}" "$1" 2>/dev/null | tail -1 | sed -n 's/.*, *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p'; }

JOBS="xes3g5m_cold:AKT xes3g5m_cold:DIMKT xes3g5m_cold:QIKT xes3g5m_temporal:DKT xes3g5m_temporal:AKT xes3g5m_temporal:DIMKT xes3g5m_temporal:QIKT"

echo "=== baselines start $(date '+%F %T') ===" | tee -a "$PROG"
for job in $JOBS; do
  ds="${job%%:*}"; m="${job##*:}"
  f="$LOG/${ds}__${m}.log"
  if grep -q "average test roc_auc" "$f" 2>/dev/null; then echo "SKIP ${ds}__${m}" | tee -a "$PROG"; continue; fi
  if pgrep -f "dataset_name $ds --model_name $m " >/dev/null; then echo "RUNNING-AWAY ${ds}__${m}" | tee -a "$PROG"; continue; fi
  echo "START ${ds}__${m} $(date '+%H:%M:%S')" | tee -a "$PROG"
  timeout 21600 $PY train_link_classification.py --dataset_name "$ds" --model_name "$m" \
    --num_neighbors 30 --num_runs 1 --num_epochs 30 --patience 8 --test_interval_epochs 1 \
    --batch_size 2000 --gpu 0 > "$f" 2>&1
  auc=$(extract "$f" "test roc_auc"); ap=$(extract "$f" "test average_precision")
  if [ -n "$auc" ]; then echo "DONE ${ds}__${m} test_auc=$auc test_ap=${ap:-NA}" | tee -a "$PROG"
  else echo "FAIL ${ds}__${m}" | tee -a "$PROG"; grep -E "Error|Traceback" "$f" | tail -3 | tee -a "$PROG"; fi
done
echo "=== baselines done $(date '+%F %T') ===" | tee -a "$PROG"
