#!/bin/bash
cd /home/ubuntu/rhr/projects/DYsemGKT || exit 1
PY=.venv/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
LOGD=outputs/experiments/logs
XES=data/processed/xes3g5m_itemcold_api_v2
COMMON="--data-dir $XES --epochs 20 --patience 6 --batch-size 1024 --num-workers 8 --seed 42 --global-stats-mode concept --feature-mode semantic --history-length 80 --semantic-extra 40 --retrieval hybrid --question-tower v3"
run(){ local tag=$1; shift; [ -f outputs/experiments/$tag/metrics.json ] && { echo SKIP $tag; return; }
  echo "===== START $tag $(date '+%F %T') ====="; $PY -m src.dysemkt.cli train "$@" --output-dir outputs/experiments/$tag > $LOGD/$tag.log 2>&1; echo "===== END $tag rc=$? $(date '+%F %T') ====="; }
run xes_qt3_cold_full $COMMON --split cold
echo "QT3_DONE $(date '+%F %T')"
