#!/bin/bash
# 阶段3b：补 DBE temporal DIMKT（缺难度文件已补）、DBE 表C（召回）、DBE/MOOC 3 seed 补齐
ROOT=/home/ubuntu/rhr/projects/DYsemGKT
cd $ROOT || exit 1
PY=$ROOT/.venv/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
LOGD=$ROOT/outputs/experiments/logs; mkdir -p $LOGD
PROG=$ROOT/outputs/experiments/stage3_progress.txt
BLOG=$ROOT/outputs/classic_baselines/logs
say(){ echo "$(date '+%F %T') [3b] $*" >> $PROG; }

say "stage3b waiting for stage3"
while ! grep -q STAGE3_ALL_DONE $PROG 2>/dev/null; do sleep 30; done
say "stage3b start"

# 1) DBE temporal DIMKT 重跑（之前缺 node_diff/skill_diff 失败）
cd $ROOT/DyGKT_classic || exit 1
f="$BLOG/dbe_kt2_temporal__DIMKT__newhost.log"
if ! tr '\r' '\n' < "$f" 2>/dev/null | grep -q "average test roc_auc"; then
  say "START dbe_kt2_temporal__DIMKT"
  timeout 21600 $PY train_link_classification.py --dataset_name dbe_kt2_temporal --model_name DIMKT \
    --num_neighbors 30 --num_runs 1 --num_epochs 30 --patience 6 --test_interval_epochs 1 \
    --batch_size 2000 --gpu 0 > "$f" 2>&1
  auc=$(tr '\r' '\n' < "$f" | grep "average test roc_auc" | tail -1 | sed -n 's/.*roc_auc[^0-9]*\([0-9.]*\).*/\1/p')
  say "END dbe_kt2_temporal__DIMKT auc=${auc:-FAIL}"
fi

cd $ROOT || exit 1
COMMON="--epochs 20 --patience 6 --batch-size 1024 --num-workers 8 --global-stats-mode concept"
runrds(){
  local tag="$1"; shift
  if [ -f "outputs/experiments/$tag/metrics.json" ]; then say "SKIP $tag"; return; fi
  say "START $tag"
  $PY -m src.dysemkt.cli train "$@" --output-dir "outputs/experiments/$tag" > "$LOGD/$tag.log" 2>&1
  say "END $tag rc=$?"
}

# 2) DBE 表C：召回机制（关时间，N=40，原始 vs 打乱）
runrds dbe_orig_nt_recent40 --data-dir data/processed/dbe_kt2_api_v2 --split cold --feature-mode semantic --ablation no-time --history-length 40 --retrieval recent $COMMON --seed 42
runrds dbe_orig_nt_semantic40 --data-dir data/processed/dbe_kt2_api_v2 --split cold --feature-mode semantic --ablation no-time --history-length 40 --retrieval semantic $COMMON --seed 42
runrds dbe_shuf_nt_recent40 --data-dir data/processed/dbe_kt2_itemcold_shuffled_api_v2 --split cold --feature-mode semantic --ablation no-time --history-length 40 --retrieval recent $COMMON --seed 42
runrds dbe_shuf_nt_semantic40 --data-dir data/processed/dbe_kt2_itemcold_shuffled_api_v2 --split cold --feature-mode semantic --ablation no-time --history-length 40 --retrieval semantic $COMMON --seed 42

# 3) DBE 主结果 3 seed 补齐（s1, s2）
for SP in cold temporal; do
  for S in 1 2; do
    runrds dbe_main_${SP}_s${S} --data-dir data/processed/dbe_kt2_api_v2 --split $SP \
      --feature-mode semantic --history-length 80 --semantic-extra 40 --retrieval hybrid --seed $S $COMMON
  done
done

# 4) MOOC 主结果 3 seed 补齐（s1, s2）
for SP in cold temporal; do
  for S in 1 2; do
    runrds mooc_main_${SP}_s${S} --data-dir data/processed/moocradar_api --split $SP \
      --feature-mode semantic --history-length 80 --semantic-extra 40 --retrieval hybrid --seed $S $COMMON
  done
done

say "STAGE3B_ALL_DONE"
