#!/bin/bash
cd /root/DYsemGKT
PY=.venv/bin/python

echo "=== [1/2] XES concept-cold recent@40 ==="
$PY -m src.dysemkt.cli train   --data-dir data/processed/xes3g5m_conceptcold_api_v2   --output-dir outputs/experiments/xes_cc_recent40_s42   --split cold --feature-mode semantic --retrieval recent   --history-length 40 --global-stats-mode concept   --epochs 30 --batch-size 256 --num-workers 4 --seed 42

echo "=== [2/2] XES concept-cold hybrid@80 ==="
$PY -m src.dysemkt.cli train   --data-dir data/processed/xes3g5m_conceptcold_api_v2   --output-dir outputs/experiments/xes_cc_hybrid80_s42   --split cold --feature-mode semantic --retrieval hybrid   --history-length 40 --semantic-extra 40 --global-stats-mode concept   --epochs 30 --batch-size 256 --num-workers 4 --seed 42

echo "ALL_XES_CC_DONE"
