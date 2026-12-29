# -*- coding: utf-8 -*-
"""在迁移后的新机上生成 moocradar_temporal 的经典基线数据（复用 classic_setup_v2 逻辑）。"""
import csv, json
from pathlib import Path
import numpy as np

REPO = Path("/home/ubuntu/rhr/projects/DYsemGKT/DyGKT_classic")
SRC  = Path("/home/ubuntu/rhr/projects/DYsemGKT/data/processed")
OUT  = REPO / "processed_data"
JOBS = {"moocradar_temporal": ("moocradar_api", "temporal_split")}

def prepare(name, source_name, split_key):
    src, out = SRC / source_name, OUT / name
    out.mkdir(parents=True, exist_ok=True)
    with np.load(src / "events.npz") as z:
        user = z["user"].astype(np.int64); item = z["item"].astype(np.int64)
        ts = z["timestamp"].astype(np.float64); label = z["label"].astype(np.float32)
        split = z[split_key].astype(np.int8)
    assert len(split) == len(user)
    assert not (set(np.unique(split)) - {0,1,2})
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
    print(f"[ok] {name} events={len(user)} split={np.bincount(split, minlength=3).tolist()}", flush=True)
    # 难度特征（DIMKT 需要）
    tr = np.flatnonzero(split == 0)
    iu = item[tr]; lab = label[tr]
    n_nodes = node.shape[0]
    skill_of = np.zeros(n_nodes, dtype=np.int64)
    skill_of[nu:] = node[nu:, 0].astype(np.int64)
    cnt = np.bincount(iu, minlength=ni).astype(np.float64)
    pos = np.bincount(iu, weights=lab.astype(np.float64), minlength=ni)
    node_diff = np.full(n_nodes, 50, dtype=np.int32)
    m = cnt > 0
    node_diff[nu:][m] = np.clip(np.rint((1 - pos[m]/cnt[m]) * 100), 0, 100).astype(np.int32)
    n_skill = int(skill_of.max()) + 1
    scnt = np.bincount(skill_of[iu], minlength=n_skill).astype(np.float64)
    spos = np.bincount(skill_of[iu], weights=lab.astype(np.float64), minlength=n_skill)
    skill_diff = np.full(n_skill, 50, dtype=np.int32)
    ms = scnt > 0
    skill_diff[ms] = np.clip(np.rint((1 - spos[ms]/scnt[ms]) * 100), 0, 100).astype(np.int32)
    np.save(out / f"ml_{name}_node_diff.npy", node_diff)
    np.save(out / f"ml_{name}_skill_diff.npy", skill_diff)
    print(f"  difficulty: items_with_train={int(m.sum())}/{ni} skills={n_skill}", flush=True)

for n,(s,k) in JOBS.items():
    prepare(n, s, k)

# 扩展 dataset choices
p = REPO / "utils" / "load_configs.py"
t = p.read_text(encoding="utf-8")
if "moocradar_temporal" not in t:
    import re
    m = re.search(r"choices=\[([^\]]*)\]", t)
    if m and "dataset" in t[:m.start()][-200:]:
        t2 = t[:m.start(1)] + m.group(1).rstrip() + ",'moocradar_temporal'" + t[m.end(1):]
        p.write_text(t2, encoding="utf-8"); print("[patch] choices += moocradar_temporal", flush=True)
    else:
        print("[warn] 未找到 dataset choices，请手工检查", flush=True)
else:
    print("[info] choices 已含 moocradar_temporal", flush=True)
