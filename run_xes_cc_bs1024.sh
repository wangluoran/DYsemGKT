#!/bin/bash
cd /root/DYsemGKT
PY=.venv/bin/python

echo "=== [1/2] recent@40 (bs1024) ==="
$PY -m src.dysemkt.cli train \
  --data-dir data/processed/xes3g5m_conceptcold_api_v2 \
  --output-dir outputs/experiments/xes_cc_recent40_bs1024_s42 \
  --split cold --feature-mode semantic --retrieval recent \
  --history-length 40 --global-stats-mode concept \
  --epochs 30 --batch-size 1024 --num-workers 8 --seed 42

echo "=== [2/2] hybrid@80 (bs1024) ==="
$PY -m src.dysemkt.cli train \
  --data-dir data/processed/xes3g5m_conceptcold_api_v2 \
  --output-dir outputs/experiments/xes_cc_hybrid80_bs1024_s42 \
  --split cold --feature-mode semantic --retrieval hybrid \
  --history-length 40 --semantic-extra 40 --global-stats-mode concept \
  --epochs 30 --batch-size 1024 --num-workers 8 --seed 42

echo "ALL_BS1024_DONE"
