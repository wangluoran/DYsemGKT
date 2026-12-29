# -*- coding: utf-8 -*-
"""从 v2 干净数据集重建 classic 基线数据（item-cold + temporal）。"""
import csv, json
from pathlib import Path
import numpy as np

REPO = Path("/root/DYsemGKT/DyGKT_classic")
SRC  = Path("/root/DYsemGKT/data/processed")
OUT  = REPO / "processed_data"

# name -> (source_dir, split_key)
JOBS = {
    "xes3g5m_cold":     ("xes3g5m_itemcold_api_v2", "cold_split"),
    "xes3g5m_temporal": ("xes3g5m_itemcold_api_v2", "temporal_split"),
    "dbe_kt2_temporal": ("dbe_kt2_api_v2",          "temporal_split"),
}

def prepare(name, source_name, split_key):
    src, out = SRC / source_name, OUT / name
    out.mkdir(parents=True, exist_ok=True)
    with np.load(src / "events.npz") as z:
        user = z["user"].astype(np.int64); item = z["item"].astype(np.int64)
        ts = z["timestamp"].astype(np.float64); label = z["label"].astype(np.float32)
        split = z[split_key].astype(np.int8)
    assert len(split) == len(user), f"{name}: split len {len(split)} != events {len(user)}"
    assert not (set(np.unique(split)) - {0,1,2}), f"{name}: bad split values {np.unique(split)}"

    qf = np.load(src / "question_features.npy").astype(np.float32)
    ctx = json.loads((src / "question_context.json").read_text(encoding="utf-8"))
    exercises = sorted({str(r.get("exercise_id") or "") for r in ctx})
    ex2i = {v:i for i,v in enumerate(exercises) if v}
    item_ex = np.asarray([ex2i.get(str(r.get("exercise_id") or ""), -1) for r in ctx], dtype=np.int64)

    nu, ni = int(user.max())+1, int(item.max())+1
    dst = item + nu
    with (out / f"ml_{name}.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["u","i","ts","idx","label"])
        w.writerows(zip(user, dst, ts, np.arange(len(user), dtype=np.int64), label.astype(np.int64)))

    node = np.zeros((nu+ni, 4), dtype=np.float32)
    node[nu:, 0] = np.maximum(item_ex, np.arange(ni))
    wd = min(3, qf.shape[1]); node[nu:, 1:1+wd] = qf[:, :wd]
    np.save(out / f"ml_{name}_node.npy", node)
    np.save(out / f"ml_{name}.npy", label[:, None].astype(np.float32))
    np.savez(out / "cold_split.npz", cold_split=split)

    c = np.bincount(split, minlength=3).tolist()
    print(f"[ok] {name:20s} src={source_name:26s} key={split_key:14s} events={len(user)} split={c}", flush=True)

for n,(s,k) in JOBS.items():
    prepare(n, s, k)

# 扩展 dataset choices
p = REPO / "utils" / "load_configs.py"
t = p.read_text(encoding="utf-8")
old = "choices=['junyi','EdnetKT1','Slepemapy', 'assist17','assist12', 'moocradar_cold','dbe_kt2_cold','xes3g5m_cold'])"
new = "choices=['junyi','EdnetKT1','Slepemapy', 'assist17','assist12', 'moocradar_cold','dbe_kt2_cold','xes3g5m_cold','xes3g5m_temporal','dbe_kt2_temporal'])"
if old in t:
    p.write_text(t.replace(old, new), encoding="utf-8"); print("[patch] dataset choices 已扩展")
else:
    print("[info] choices 已含新数据集" if "xes3g5m_temporal" in t else "[warn] 未匹配到 choices，需手工检查")
print("[done]")
