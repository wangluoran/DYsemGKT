#!/bin/bash
LANE=D; source /home/ubuntu/rhr/projects/DYsemGKT/run_lane_common.sh
PY=$ROOT/.venv/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
BLOG=$ROOT/outputs/classic_baselines/logs
cd $ROOT/DyGKT_classic || exit 1
ulimit -n 65536
# DBE + MOOC 经典基线 3 seed；XES 除 AKT 外 3 seed
JOBS=""
for DS in dbe_kt2_cold dbe_kt2_temporal moocradar_cold moocradar_temporal; do
  for M in DKT AKT DIMKT QIKT; do JOBS="$JOBS $DS:$M"; done
done
JOBS="$JOBS xes3g5m_cold:DKT xes3g5m_cold:DIMKT xes3g5m_cold:QIKT xes3g5m_temporal:DKT xes3g5m_temporal:DIMKT xes3g5m_temporal:QIKT"
for job in $JOBS; do
  ds="${job%%:*}"; m="${job##*:}"
  f="$BLOG/${ds}__${m}_seed012.log"
  if tr '\r' '\n' < "$f" 2>/dev/null | grep -q "average test roc_auc"; then say "SKIP ${ds}__${m}"; continue; fi
  say "START ${ds}__${m} x3"
  timeout 43200 $PY train_link_classification.py --dataset_name "$ds" --model_name "$m" \
    --num_neighbors 30 --num_runs 3 --num_epochs 30 --patience 6 --test_interval_epochs 1 \
    --batch_size 2000 --gpu 0 > "$f" 2>&1
  auc=$(tr '\r' '\n' < "$f" | grep "average test roc_auc" | tail -1 | sed -n 's/.*roc_auc[^0-9]*\([0-9.]*\).*/\1/p')
  say "END ${ds}__${m} rc=$? auc=${auc:-FAIL}"
done
say "LANE_D_ALL_DONE"
