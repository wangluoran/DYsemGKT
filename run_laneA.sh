#!/bin/bash
LANE=A; source /home/ubuntu/rhr/projects/DYsemGKT/run_lane_common.sh
# 1) XES 语义基线 3 seeds
for SP in cold temporal; do for S in 0 1 2; do
  runrds xes_sem_${SP}_s${S} --model sem_baseline --data-dir $XES --split $SP --feature-mode semantic --retrieval recent --history-length 40 --seed $S $COMMON
done; done
# 2) XES id-mode 题目塔 3 seeds
for S in 0 1 2; do
  runrds xes_id_with_qt_s${S} --data-dir $XES --split cold --feature-mode id --history-length 40 --retrieval recent --seed $S $COMMON
  runrds xes_id_no_qt_s${S} --data-dir $XES --split cold --feature-mode id --history-length 40 --retrieval recent --ablation no-question-tower --seed $S $COMMON
done
# 3) XES 召回（orig/shuf × recent/semantic）3 seeds
for S in 0 1 2; do
  runrds xes_orig_nt_recent40_s${S} --data-dir $XES --split cold --feature-mode semantic --ablation no-time --history-length 40 --retrieval recent --seed $S $COMMON
  runrds xes_orig_nt_semantic40_s${S} --data-dir $XES --split cold --feature-mode semantic --ablation no-time --history-length 40 --retrieval semantic --seed $S $COMMON
  runrds xes_shuf_nt_recent40_s${S} --data-dir $SHUF --split cold --feature-mode semantic --ablation no-time --history-length 40 --retrieval recent --seed $S $COMMON
  runrds xes_shuf_nt_semantic40_s${S} --data-dir $SHUF --split cold --feature-mode semantic --ablation no-time --history-length 40 --retrieval semantic --seed $S $COMMON
done
say "LANE_A_ALL_DONE"
