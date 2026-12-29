# -*- coding: utf-8 -*-
"""在 classic 仓库上生成 item-cold 数据集，并打 cold_split / 无 pandas 补丁。"""

import csv
import json
import shutil
from pathlib import Path

import numpy as np

REPO = Path("/root/DYsemGKT/DyGKT_classic")
SRC = Path("/root/DYsemGKT/data/processed")
OUT = REPO / "processed_data"

# 数据集名 -> 源目录
DATASETS = {
    "moocradar_cold": "moocradar_api",
    "dbe_kt2_cold": "dbe_kt2_api_v2",
    "xes3g5m_cold": "xes3g5m_itemcold_api",
}


def prepare(name: str, source_name: str) -> None:
    src = SRC / source_name
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)

    with np.load(src / "events.npz") as z:
        user = z["user"].astype(np.int64)
        item = z["item"].astype(np.int64)
        timestamp = z["timestamp"].astype(np.float64)
        label = z["label"].astype(np.float32)
        cold_split = z["cold_split"].astype(np.int8)

    qf = np.load(src / "question_features.npy").astype(np.float32)
    context = json.loads((src / "question_context.json").read_text(encoding="utf-8"))
    exercises = sorted({str(r.get("exercise_id") or "") for r in context})
    ex_to_idx = {v: i for i, v in enumerate(exercises) if v}
    item_exercise = np.asarray(
        [ex_to_idx.get(str(r.get("exercise_id") or ""), -1) for r in context], dtype=np.int64
    )

    num_users = int(user.max()) + 1
    num_items = int(item.max()) + 1
    dst = item + num_users
    event_idx = np.arange(len(user), dtype=np.int64)

    with (out / f"ml_{name}.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["u", "i", "ts", "idx", "label"])
        w.writerows(zip(user, dst, timestamp, event_idx, label.astype(np.int64)))

    # 官方实现只读取前 4 列：skill + 3 维语义
    node = np.zeros((num_users + num_items, 4), dtype=np.float32)
    node[num_users:, 0] = np.maximum(item_exercise, np.arange(num_items))
    width = min(3, qf.shape[1])
    node[num_users:, 1 : 1 + width] = qf[:, :width]

    np.save(out / f"ml_{name}_node.npy", node)
    np.save(out / f"ml_{name}.npy", label[:, None].astype(np.float32))
    np.savez(out / "cold_split.npz", cold_split=cold_split)

    counts = np.bincount(cold_split, minlength=3).tolist()
    print(f"[data] {name}: events={len(user)} nodes={len(node)} split={counts}", flush=True)


def patch_dataloader() -> None:
    path = REPO / "utils" / "DataLoader.py"
    text = path.read_text(encoding="utf-8")

    # 1) 去掉 pandas 依赖，改用 np.genfromtxt
    text = text.replace("import pandas as pd\n", "")
    text = text.replace(
        "graph_df = pd.read_csv('./processed_data/{}/ml_{}.csv'.format(dataset_name, dataset_name))",
        "graph_df = np.genfromtxt('./processed_data/{}/ml_{}.csv'.format(dataset_name, dataset_name), "
        "delimiter=',', names=True, dtype=None, encoding='utf-8')",
    )
    text = text.replace("    print(graph_df.head(2))#.shape,node_raw_features.shape[0], edge_raw_features.shape[0]\n", "")

    start = text.index("def get_link_classification_data")
    before, body = text[:start], text[start:]
    for field in ("u", "i", "ts", "idx", "label"):
        body = body.replace(f"graph_df.{field}.values", f"graph_df.{field}")
    body = body.replace("graph_df.ts", "graph_df['ts']")

    if "import os\n" not in before:
        before = before.replace("import ast\n", "import ast\nimport os\n", 1)

    needle = "    labels = graph_df.label\n"
    if "split_path = './processed_data/{}/cold_split.npz'" in body:
        print("[patch] DataLoader 已包含 cold_split 分支，跳过", flush=True)
    else:
        lines = [
            needle,
            "    split_path = './processed_data/{}/cold_split.npz'.format(dataset_name)\n",
            "    if os.path.exists(split_path):\n",
            "        cold_split = np.load(split_path)['cold_split']\n",
            "        if len(cold_split) != len(graph_df) or set(np.unique(cold_split)) - {0, 1, 2}:\n",
            "            raise ValueError('invalid cold_split')\n",
            "        full_data = Data(src_node_ids=src_node_ids, dst_node_ids=dst_node_ids, "
            "node_interact_times=node_interact_times, edge_ids=edge_ids, labels=labels)\n",
            "        train_mask, val_mask, test_mask = cold_split == 0, cold_split == 1, cold_split == 2\n",
            "        train_data = Data(src_node_ids=src_node_ids[train_mask], dst_node_ids=dst_node_ids[train_mask], "
            "node_interact_times=node_interact_times[train_mask], edge_ids=edge_ids[train_mask], labels=labels[train_mask])\n",
            "        val_data = Data(src_node_ids=src_node_ids[val_mask], dst_node_ids=dst_node_ids[val_mask], "
            "node_interact_times=node_interact_times[val_mask], edge_ids=edge_ids[val_mask], labels=labels[val_mask])\n",
            "        test_data = Data(src_node_ids=src_node_ids[test_mask], dst_node_ids=dst_node_ids[test_mask], "
            "node_interact_times=node_interact_times[test_mask], edge_ids=edge_ids[test_mask], labels=labels[test_mask])\n",
            "        empty = Data(src_node_ids=src_node_ids[:0], dst_node_ids=dst_node_ids[:0], "
            "node_interact_times=node_interact_times[:0], edge_ids=edge_ids[:0], labels=labels[:0])\n",
            "        print('Using provided item-cold split:', train_data.num_interactions, "
            "val_data.num_interactions, test_data.num_interactions, flush=True)\n",
            "        return node_raw_features, edge_raw_features, full_data, train_data, val_data, "
            "test_data, empty, empty\n",
        ]
        assert needle in body, "labels anchor not found"
        body = body.replace(needle, "".join(lines), 1)
        print("[patch] DataLoader cold_split 分支已注入", flush=True)
    path.write_text(before + body, encoding="utf-8")

    # 2) 邻居采样只用训练段，避免测试边被采样为「历史」
    train = REPO / "train_link_classification.py"
    tt = train.read_text(encoding="utf-8")
    old = "get_neighbor_sampler(data=full_data, sample_neighbor_strategy=args.sample_neighbor_strategy,"
    if old in tt:
        tt = tt.replace(old, "get_neighbor_sampler(data=train_data, sample_neighbor_strategy=args.sample_neighbor_strategy,", 1)
        train.write_text(tt, encoding="utf-8")
        print("[patch] 邻居采样切换到 train_data", flush=True)
    else:
        print("[patch] train 采样器已是 train_data 或未找到锚点", flush=True)


def patch_dataset_choices() -> None:
    path = REPO / "utils" / "load_configs.py"
    text = path.read_text(encoding="utf-8")
    old = "choices=['junyi','EdnetKT1','Slepemapy', 'assist17','assist12'])"
    new = "choices=['junyi','EdnetKT1','Slepemapy', 'assist17','assist12', 'moocradar_cold','dbe_kt2_cold','xes3g5m_cold'])"
    if old in text:
        path.write_text(text.replace(old, new), encoding="utf-8")
        print("[patch] dataset choices 已扩展", flush=True)
    else:
        print("[patch] dataset choices 已是目标状态", flush=True)


if __name__ == "__main__":
    for name, source in DATASETS.items():
        prepare(name, source)
    patch_dataloader()
    patch_dataset_choices()

    # 3) 旧复制过来的 official_DyGKT 目录清理（若存在）
    stale = Path("/root/official_DyGKT")
    if stale.exists():
        print(f"[info] 存在旧目录 {stale}，本次未使用", flush=True)

    print("[done] 数据集与补丁就绪", flush=True)
    for p in sorted(OUT.iterdir()):
        if p.is_dir():
            print("  ", p.name, sorted(x.name for x in p.iterdir()))
