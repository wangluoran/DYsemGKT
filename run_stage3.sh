#!/bin/bash
# 阶段三：DBE-KT2 与 MOOCRadar 在新机（cu128）重跑全部对比实验
ROOT=/home/ubuntu/rhr/projects/DYsemGKT
cd $ROOT || exit 1
PY=$ROOT/.venv/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
LOGD=$ROOT/outputs/experiments/logs; mkdir -p $LOGD
PROG=$ROOT/outputs/experiments/stage3_progress.txt
BLOG=$ROOT/outputs/classic_baselines/logs
say(){ echo "$(date '+%F %T') $*" >> $PROG; }
say "stage3 start"

# 旧机日志归档，避免与新结果混淆
mkdir -p $BLOG/_archive_prev_host
for f in $BLOG/dbe_*.log $BLOG/mooc*.log; do [ -f "$f" ] && mv "$f" $BLOG/_archive_prev_host/; done

# ---- 1. DBE 经典基线（4 模型 × 2 划分）----
cd $ROOT/DyGKT_classic || exit 1
ulimit -n 65536
for DS in dbe_kt2_cold dbe_kt2_temporal; do
  for M in DKT AKT DIMKT QIKT; do
    f="$BLOG/${DS}__${M}__newhost.log"
    if tr '\r' '\n' < "$f" 2>/dev/null | grep -q "average test roc_auc"; then say "SKIP ${DS}__${M}"; continue; fi
    say "START ${DS}__${M}"
    timeout 21600 $PY train_link_classification.py --dataset_name "$DS" --model_name "$M" \
      --num_neighbors 30 --num_runs 1 --num_epochs 30 --patience 6 --test_interval_epochs 1 \
      --batch_size 2000 --gpu 0 > "$f" 2>&1
    auc=$(tr '\r' '\n' < "$f" | grep "average test roc_auc" | tail -1 | sed -n 's/.*roc_auc[^0-9]*\([0-9.]*\).*/\1/p')
    say "END ${DS}__${M} rc=$? auc=${auc:-FAIL}"
  done
done

# ---- 2. DBE 上 RDSGKT 与语义基线 ----
cd $ROOT || exit 1
COMMON="--epochs 20 --patience 6 --batch-size 1024 --num-workers 8 --global-stats-mode concept"
runrds(){
  local tag="$1"; shift
  if [ -f "outputs/experiments/$tag/metrics.json" ]; then say "SKIP $tag"; return; fi
  say "START $tag"
  $PY -m src.dysemkt.cli train "$@" --output-dir "outputs/experiments/$tag" > "$LOGD/$tag.log" 2>&1
  say "END $tag rc=$?"
}
for SP in cold temporal; do
  runrds dbe_main_${SP}_s0 --data-dir data/processed/dbe_kt2_api_v2 --split $SP --feature-mode semantic \
    --history-length 80 --semantic-extra 40 --retrieval hybrid --seed 0 $COMMON
  runrds dbe_sem_${SP} --model sem_baseline --data-dir data/processed/dbe_kt2_api_v2 --split $SP --feature-mode semantic \
    --retrieval recent --history-length 40 --seed 42 $COMMON
done

# ---- 3. MOOCRadar 上 RDSGKT 与语义基线 ----
for SP in cold temporal; do
  runrds mooc_main_${SP}_s0 --data-dir data/processed/moocradar_api --split $SP --feature-mode semantic \
    --history-length 80 --semantic-extra 40 --retrieval hybrid --seed 0 $COMMON
  runrds mooc_sem_${SP} --model sem_baseline --data-dir data/processed/moocradar_api --split $SP --feature-mode semantic \
    --retrieval recent --history-length 40 --seed 42 $COMMON
done

# ---- 4. MOOCRadar 经典基线 ----
cd $ROOT/DyGKT_classic || exit 1
for DS in moocradar_cold moocradar_temporal; do
  for M in DKT AKT DIMKT QIKT; do
    f="$BLOG/${DS}__${M}__newhost.log"
    if tr '\r' '\n' < "$f" 2>/dev/null | grep -q "average test roc_auc"; then say "SKIP ${DS}__${M}"; continue; fi
    say "START ${DS}__${M}"
    timeout 21600 $PY train_link_classification.py --dataset_name "$DS" --model_name "$M" \
      --num_neighbors 30 --num_runs 1 --num_epochs 30 --patience 6 --test_interval_epochs 1 \
      --batch_size 2000 --gpu 0 > "$f" 2>&1
    auc=$(tr '\r' '\n' < "$f" | grep "average test roc_auc" | tail -1 | sed -n 's/.*roc_auc[^0-9]*\([0-9.]*\).*/\1/p')
    say "END ${DS}__${M} rc=$? auc=${auc:-FAIL}"
  done
done
say "STAGE3_ALL_DONE"
