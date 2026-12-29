#!/bin/bash
# 公共函数：多种子补跑
ROOT=/home/ubuntu/rhr/projects/DYsemGKT
cd $ROOT || exit 1
PY=$ROOT/.venv/bin/python
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3
LOGD=$ROOT/outputs/experiments/logs; mkdir -p $LOGD
PROG=$ROOT/outputs/experiments/seed_progress.txt
say(){ echo "$(date '+%F %T') [$LANE] $*" >> $PROG; }
runrds(){
  local tag="$1"; shift
  if [ -f "outputs/experiments/$tag/metrics.json" ]; then say "SKIP $tag"; return; fi
  say "START $tag"
  $PY -m src.dysemkt.cli train "$@" --output-dir "outputs/experiments/$tag" > "$LOGD/$tag.log" 2>&1
  local rc=$?
  say "END $tag rc=$rc"
  [ $rc -ne 0 ] && echo "FAILED $tag" >> "$PROG"
}
COMMON="--epochs 20 --patience 6 --batch-size 1024 --num-workers 4 --global-stats-mode concept"
XES=data/processed/xes3g5m_itemcold_api_v2
SHUF=data/processed/xes3g5m_itemcold_shuffled_api_v2
DBE=data/processed/dbe_kt2_api_v2
DBES=data/processed/dbe_kt2_itemcold_shuffled_api_v2
MOOC=data/processed/moocradar_api
