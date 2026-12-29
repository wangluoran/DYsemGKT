#!/bin/bash
LANE=C; source /home/ubuntu/rhr/projects/DYsemGKT/run_lane_common.sh
# 1) DBE 语义基线 3 seeds
for SP in cold temporal; do for S in 0 1 2; do
  runrds dbe_sem_${SP}_s${S} --model sem_baseline --data-dir $DBE --split $SP --feature-mode semantic --retrieval recent --history-length 40 --seed $S $COMMON
done; done
# 2) DBE 召回 3 seeds
for S in 0 1 2; do
  for SP in cold; do
    runrds dbe_orig_nt_recent40_s${S} --data-dir $DBE --split $SP --feature-mode semantic --ablation no-time --history-length 40 --retrieval recent --seed $S $COMMON
    runrds dbe_orig_nt_semantic40_s${S} --data-dir $DBE --split $SP --feature-mode semantic --ablation no-time --history-length 40 --retrieval semantic --seed $S $COMMON
    runrds dbe_shuf_nt_recent40_s${S} --data-dir $DBES --split $SP --feature-mode semantic --ablation no-time --history-length 40 --retrieval recent --seed $S $COMMON
    runrds dbe_shuf_nt_semantic40_s${S} --data-dir $DBES --split $SP --feature-mode semantic --ablation no-time --history-length 40 --retrieval semantic --seed $S $COMMON
  done
done
# 3) MOOC 语义基线 3 seeds
for SP in cold temporal; do for S in 0 1 2; do
  runrds mooc_sem_${SP}_s${S} --model sem_baseline --data-dir $MOOC --split $SP --feature-mode semantic --retrieval recent --history-length 40 --seed $S $COMMON
done; done
say "LANE_C_ALL_DONE"
