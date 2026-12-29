#!/bin/bash
LANE=E; source /home/ubuntu/rhr/projects/DYsemGKT/run_lane_common.sh
ABL="--data-dir $XES --feature-mode semantic --history-length 80 --semantic-extra 40 --retrieval hybrid"
S=2
for A in no-time no-student-tower no-question-tower no-residual no-structure; do
  case $A in
    no-time) nm=no_time;; no-student-tower) nm=no_student;; no-question-tower) nm=no_question;;
    no-residual) nm=no_residual;; no-structure) nm=no_structure;;
  esac
  runrds xes_abl_${nm}_s${S} $ABL --split cold --ablation $A --seed $S $COMMON
  runrds xes_tmp_${nm}_s${S} $ABL --split temporal --ablation $A --seed $S $COMMON
done
say "LANE_E_ALL_DONE"
