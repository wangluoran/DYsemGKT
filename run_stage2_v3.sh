#!/bin/bash
# 第二阶段修正版 v3：修复进度文件相对路径 bug；QIKT 降 batch 防 OOM；自动跳过已完成
ROOT=/home/ubuntu/rhr/projects/DYsemGKT
cd $ROOT || exit 1
PY=$ROOT/.venv/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
LOGD=$ROOT/outputs/experiments/logs; mkdir -p $LOGD
PROG=$ROOT/outputs/experiments/stage2_progress.txt
XES=data/processed/xes3g5m_itemcold_api_v2
COMMON="--epochs 20 --patience 6 --batch-size 1024 --num-workers 8 --global-stats-mode concept"
BLOG=$ROOT/outputs/classic_baselines/logs
say(){ echo "$(date '+%F %T') $*" >> $PROG; }

say "v3 start; waiting for any running train_link to finish"
while pgrep -f train_link_classification >/dev/null; do sleep 30; done

# ---- B. ID 基线（续跑） ----
cd $ROOT/DyGKT_classic || exit 1
ulimit -n 65536
for DS in xes3g5m_cold xes3g5m_temporal; do
  for M in DKT AKT DIMKT QIKT; do
    f="$BLOG/${DS}__${M}.log"
    if tr '\r' '\n' < "$f" 2>/dev/null | grep -q "average test roc_auc"; then say "SKIP ${DS}__${M}"; continue; fi
    BS=2000
    say "START ${DS}__${M} bs=$BS"
    timeout 21600 $PY train_link_classification.py --dataset_name "$DS" --model_name "$M" \
      --num_neighbors 30 --num_runs 1 --num_epochs 30 --patience 6 --test_interval_epochs 1 \
      --batch_size $BS --gpu 0 > "$f" 2>&1
    rc=$?
    auc=$(tr '\r' '\n' < "$f" | grep "average test roc_auc" | tail -1 | sed -n 's/.*roc_auc[^0-9]*\([0-9.]*\).*/\1/p')
    say "END ${DS}__${M} rc=$rc auc=${auc:-FAIL}"
  done
done

# ---- C. RDSGKT 3 seed ----
cd $ROOT || exit 1
runrds(){
  local tag="$1"; shift
  if [ -f "outputs/experiments/$tag/metrics.json" ]; then say "SKIP $tag"; return; fi
  say "START $tag"
  $PY -m src.dysemkt.cli train "$@" --output-dir "outputs/experiments/$tag" > "$LOGD/$tag.log" 2>&1
  say "END $tag rc=$?"
}
for SP in cold temporal; do
  for S in 0 1 2; do
    runrds xes_main_${SP}_s${S} --data-dir $XES --split $SP --feature-mode semantic \
      --history-length 80 --semantic-extra 40 --retrieval hybrid --seed $S $COMMON
  done
done

# ---- D. AKT 3 seed ----
cd $ROOT/DyGKT_classic || exit 1
for DS in xes3g5m_cold xes3g5m_temporal; do
  f="$BLOG/${DS}__AKT_seed012.log"
  if tr '\r' '\n' < "$f" 2>/dev/null | grep -q "average test roc_auc"; then say "SKIP ${DS}__AKT_x3"; continue; fi
  say "START ${DS}__AKT_x3"
  timeout 21600 $PY train_link_classification.py --dataset_name "$DS" --model_name AKT \
    --num_neighbors 30 --num_runs 3 --num_epochs 30 --patience 6 --test_interval_epochs 1 \
    --batch_size 2000 --gpu 0 > "$f" 2>&1
  say "END ${DS}__AKT_x3"
done
say "STAGE2_ALL_DONE"
