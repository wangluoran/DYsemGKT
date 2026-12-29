#!/bin/bash
# RDSGKT 论文实验队列  seed=42  每组独立日志
cd /root/DYsemGKT
PY=.venv/bin/python
# 容器仅有 12 核 CPU 配额：限制线程避免 9 进程×48 线程互相踩踏
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
LOGD=outputs/experiments/logs
mkdir -p $LOGD
XES=data/processed/xes3g5m_itemcold_api_v2
SHUF=data/processed/xes3g5m_itemcold_shuffled_api_v2
COMMON="--epochs 20 --patience 6 --batch-size 1024 --num-workers 10 --seed 42 --global-stats-mode concept"

run () {
  local tag="$1"; shift
  if [ -f "outputs/experiments/$tag/metrics.json" ]; then echo "SKIP $tag $(date '+%H:%M:%S')"; return; fi
  echo "===== START $tag $(date '+%F %T') ====="
  $PY -m src.dysemkt.cli train "$@" --output-dir "outputs/experiments/$tag" > "$LOGD/$tag.log" 2>&1
  local rc=$?
  echo "===== END $tag rc=$rc $(date '+%F %T') ====="
  [ $rc -ne 0 ] && echo "!!!! FAILED $tag，见 $LOGD/$tag.log"
}

# ---------- P1 表C：召回机制（关时间，N=40）----------
run xes_shuf_nt_recent40   --data-dir $SHUF --split cold --feature-mode semantic --ablation no-time --history-length 40 --retrieval recent   $COMMON
run xes_shuf_nt_semantic40 --data-dir $SHUF --split cold --feature-mode semantic --ablation no-time --history-length 40 --retrieval semantic $COMMON
run xes_orig_nt_recent40   --data-dir $XES  --split cold --feature-mode semantic --ablation no-time --history-length 40 --retrieval recent   $COMMON
run xes_orig_nt_semantic40 --data-dir $XES  --split cold --feature-mode semantic --ablation no-time --history-length 40 --retrieval semantic $COMMON

# ---------- P2 表D：item-cold 消融（完整 = hybrid80）----------
ABL="--data-dir $XES --split cold --feature-mode semantic --history-length 80 --semantic-extra 40 --retrieval hybrid"
run xes_abl_full          $ABL $COMMON
run xes_abl_no_time       $ABL $COMMON --ablation no-time
run xes_abl_no_student    $ABL $COMMON --ablation no-student-tower
run xes_abl_no_question   $ABL $COMMON --ablation no-question-tower
run xes_abl_no_residual   $ABL $COMMON --ablation no-residual
run xes_abl_no_structure  $ABL $COMMON --ablation no-structure

# ---------- P3 表B/D：temporal 划分 ----------
ABT="--data-dir $XES --split temporal --feature-mode semantic --history-length 80 --semantic-extra 40 --retrieval hybrid"
run xes_tmp_full          $ABT $COMMON
run xes_tmp_no_time       $ABT $COMMON --ablation no-time
run xes_tmp_no_student    $ABT $COMMON --ablation no-student-tower
run xes_tmp_no_question   $ABT $COMMON --ablation no-question-tower
run xes_tmp_no_residual   $ABT $COMMON --ablation no-residual
run xes_tmp_no_structure  $ABT $COMMON --ablation no-structure

# ---------- P4 表E：id 模式题目塔 ----------
IDM="--data-dir $XES --split cold --feature-mode id --history-length 40 --retrieval recent"
run xes_id_with_qt   $IDM $COMMON
run xes_id_no_qt     $IDM $COMMON --ablation no-question-tower

echo "ALL_QUEUE_DONE $(date '+%F %T')"
