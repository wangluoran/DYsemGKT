#!/bin/bash
cd /root/DYsemGKT
PY=.venv/bin/python
DS=data/processed/dbe_kt2_itemcold_shuffled_api_v2
COMMON="--data-dir $DS --split cold --feature-mode semantic --ablation no-time --history-length 40 --global-stats-mode concept --epochs 30 --batch-size 256 --num-workers 4 --seed 42"

for MODE in recent semantic concept; do
  echo "=== DBE-SHUF $MODE@40 no-time ==="
  $PY -m src.dysemkt.cli train $COMMON --retrieval $MODE \
    --output-dir outputs/experiments/dbeshuf_${MODE}40_nt
done
echo DBE_SHUF_DONE
