#!/bin/bash
# 第二阶段：语义基线 + ID 基线 + 3 seed
cd /home/ubuntu/rhr/projects/DYsemGKT || exit 1
PY=/home/ubuntu/rhr/projects/DYsemGKT/.venv/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
LOGD=outputs/experiments/logs; mkdir -p $LOGD
PROG=outputs/experiments/stage2_progress.txt
XES=data/processed/xes3g5m_itemcold_api_v2
COMMON="--epochs 20 --patience 6 --batch-size 1024 --num-workers 8 --global-stats-mode concept"

say(){ echo "$(date '+%F %T') $*" >> $PROG; }

say "waiting for stage1"
while ! grep -q ALL_QUEUE_DONE outputs/experiments/paper_queue.log 2>/dev/null; do sleep 60; done
say "stage1 done, start stage2"

runrds(){
  local tag="$1"; shift
  if [ -f "outputs/experiments/$tag/metrics.json" ]; then say "SKIP $tag"; return; fi
  say "START $tag"
  $PY -m src.dysemkt.cli train "$@" --output-dir "outputs/experiments/$tag" > "$LOGD/$tag.log" 2>&1
  say "END $tag rc=$?"
}

# ---- A. 语义基线（表 A 参照物）----
for SP in cold temporal; do
  runrds xes_sem_$SP --model sem_baseline --data-dir $XES --split $SP \
    --feature-mode semantic --retrieval recent --history-length 40 --seed 42 $COMMON
done

# ---- B. ID 基线 4 模型 × 2 划分 ----
cd /home/ubuntu/rhr/projects/DYsemGKT/DyGKT_classic || exit 1
ulimit -n 65536
BLOG=/home/ubuntu/rhr/projects/DYsemGKT/outputs/classic_baselines/logs
mkdir -p "$BLOG"
for DS in xes3g5m_cold xes3g5m_temporal; do
  for M in DKT AKT DIMKT QIKT; do
    f="$BLOG/${DS}__${M}.log"
    if grep -q "average test roc_auc" "$f" 2>/dev/null; then say "SKIP ${DS}__${M}"; continue; fi
    say "START ${DS}__${M}"
    timeout 21600 $PY train_link_classification.py --dataset_name "$DS" --model_name "$M" \
      --num_neighbors 30 --num_runs 1 --num_epochs 30 --patience 6 --test_interval_epochs 1 \
      --batch_size 2000 --gpu 0 > "$f" 2>&1
    auc=$(grep "average test roc_auc" "$f" | tail -1 | sed -n 's/.*, *\([0-9.]*\).*/\1/p')
    say "END ${DS}__${M} auc=${auc:-FAIL}"
  done
done

# ---- C. 3 seed 显著性 ----
cd /home/ubuntu/rhr/projects/DYsemGKT
for SP in cold temporal; do
  for S in 0 1 2; do
    runrds xes_main_${SP}_s${S} --data-dir $XES --split $SP --feature-mode semantic \
      --history-length 80 --semantic-extra 40 --retrieval hybrid --seed $S $COMMON
  done
done

# ---- D. 3 seed 基线 AKT ----
cd /home/ubuntu/rhr/projects/DYsemGKT/DyGKT_classic || exit 1
for DS in xes3g5m_cold xes3g5m_temporal; do
  f="$BLOG/${DS}__AKT_seed012.log"
  if grep -q "average test roc_auc" "$f" 2>/dev/null; then say "SKIP ${DS}__AKT_x3"; continue; fi
  say "START ${DS}__AKT_x3"
  timeout 21600 $PY train_link_classification.py --dataset_name "$DS" --model_name AKT \
    --num_neighbors 30 --num_runs 3 --num_epochs 30 --patience 6 --test_interval_epochs 1 \
    --batch_size 2000 --gpu 0 > "$f" 2>&1
  say "END ${DS}__AKT_x3"
done

say "STAGE2_ALL_DONE"
