#!/bin/bash
# 题目塔 v2（难度塔）验证：独占 GPU，与 v1 full / no-question 对照
cd /home/ubuntu/rhr/projects/DYsemGKT || exit 1
PY=.venv/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
LOGD=outputs/experiments/logs; mkdir -p $LOGD
XES=data/processed/xes3g5m_itemcold_api_v2
COMMON="--data-dir $XES --epochs 20 --patience 6 --batch-size 1024 --num-workers 8 --seed 42 --global-stats-mode concept --feature-mode semantic --history-length 80 --semantic-extra 40 --retrieval hybrid --question-tower v2"
run(){ local tag=$1; shift; [ -f outputs/experiments/$tag/metrics.json ] && { echo SKIP $tag; return; }
  echo "===== START $tag $(date '+%F %T') ====="; $PY -m src.dysemkt.cli train "$@" --output-dir outputs/experiments/$tag > $LOGD/$tag.log 2>&1; echo "===== END $tag rc=$? $(date '+%F %T') ====="; }
run xes_qt2_cold_full $COMMON --split cold
run xes_qt2_tmp_full  $COMMON --split temporal
echo "QT2_DONE $(date '+%F %T')"
