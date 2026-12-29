#!/usr/bin/env python
"""XES3G5M 干净预处理（重写版，内存优化 <1GB）。

修复：
  Bug A/B: timestamps 毫秒 -> 秒；-1 缺失与早于 2018-01-01 的异常脏值整条丢弃。
  概念:    CSV concepts 列（知识点数字 ID）经 kc_routes_map.json 映射为文本；
           questions.json 的 kc_routes 已是文本层级路径，本脚本转成 " > "。
  划分:    temporal_split 用官方学生 fold；cold_split 用题目 item-cold 70/15/15。

用法: python preprocess_xes_clean.py <raw_dir> <out_dir> [seed]
"""
from __future__ import annotations

import csv
import json
import sys
from array import array
from pathlib import Path

import numpy as np

from src.dysemkt.text import APITextEncoder
from src.dysemkt.io import sha256_file, write_json

MIN_VALID_TS_MS = 1514764800000  # 2018-01-01 00:00:00 UTC 毫秒


def parse_values(value: str) -> list[str]:
    return [x.strip() for x in (value or "").split(",")]


def question_text(detail: dict) -> str:
    parts = []
    content = str(detail.get("content") or "").strip()
    if content:
        parts.append("题目：" + content)
    options = detail.get("options") or detail.get("option") or {}
    if isinstance(options, dict) and options:
        parts.append("选项：" + " ".join(f"{k}. {v}" for k, v in sorted(options.items())))
    routes = detail.get("kc_routes") or []
    if routes:
        parts.append("知识点路径：" + "；".join(str(x).replace("----", " > ") for x in routes))
    return "\n".join(parts) or "题目 " + str(detail.get("id", ""))


def main(raw_dir: Path, out_dir: Path, seed: int = 42) -> None:
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    train_valid = raw_dir / "train_valid_sequences.csv"
    test = raw_dir / "test.csv"
    questions_path = raw_dir / "questions.json"
    kc_map_path = raw_dir / "kc_routes_map.json"
    for p in (train_valid, test, questions_path, kc_map_path):
        if not p.exists():
            raise FileNotFoundError(p)

    kc_map = json.loads(kc_map_path.read_text(encoding="utf-8"))
    details = json.loads(questions_path.read_text(encoding="utf-8"))

    users: dict[str, int] = {}
    items: dict[str, int] = {}
    item_kc: dict[str, set[str]] = {}
    ts_a = array("q")
    user_a = array("q")
    item_a = array("q")
    label_a = array("b")
    split_a = array("b")
    n_missing_ts = 0
    n_anomalous_ts = 0
    n_rejected = 0

    def read_sequences(path: Path, fold_default: int) -> None:
        nonlocal n_missing_ts, n_anomalous_ts, n_rejected
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for record in csv.DictReader(handle):
                uid_raw = str(record.get("uid") or "").strip()
                qs = parse_values(record.get("questions", ""))
                ys = parse_values(record.get("responses", ""))
                ts = parse_values(record.get("timestamps", ""))
                cs = parse_values(record.get("concepts", ""))
                fold = int(record.get("fold", fold_default))
                if not uid_raw:
                    continue
                if fold < 0:
                    temporal = 2  # test 学生（fold=-1）
                elif fold == 0:
                    temporal = 1  # 验证学生
                else:
                    temporal = 0  # 训练学生（fold 1-4）
                uid = users.setdefault(uid_raw, len(users))
                n = min(len(qs), len(ys), len(ts))
                for i in range(n):
                    qid = qs[i]
                    if qid in {"", "-1"} or ys[i] not in {"0", "1"}:
                        n_rejected += 1
                        continue
                    try:
                        ts_ms = int(float(ts[i]))
                    except (ValueError, TypeError):
                        n_rejected += 1
                        continue
                    if ts_ms == -1 or ts_ms < 0:
                        n_missing_ts += 1
                        continue
                    if ts_ms < MIN_VALID_TS_MS:
                        n_anomalous_ts += 1
                        continue
                    ts_sec = ts_ms // 1000
                    item = items.setdefault(qid, len(items))
                    kc_id = cs[i] if i < len(cs) else ""
                    kc_name = kc_map.get(kc_id, "") if kc_id else ""
                    if kc_name:
                        item_kc.setdefault(qid, set()).add(kc_name)
                    ts_a.append(ts_sec)
                    user_a.append(uid)
                    item_a.append(item)
                    label_a.append(int(ys[i]))
                    split_a.append(temporal)

    read_sequences(train_valid, fold_default=0)
    print(f"read train_valid done; events={len(ts_a)}", flush=True)
    read_sequences(test, fold_default=2)
    print(f"read test done; events={len(ts_a)}", flush=True)

    if len(ts_a) < 3:
        raise ValueError("not enough valid XES3G5M interactions")

    timestamp = np.frombuffer(ts_a, dtype=np.int64).copy()
    user = np.frombuffer(user_a, dtype=np.int64).copy()
    item = np.frombuffer(item_a, dtype=np.int64).copy()
    label = np.frombuffer(label_a, dtype=np.int8).astype(np.float32)
    temporal_split = np.frombuffer(split_a, dtype=np.int8).copy()

    order = np.lexsort((user, timestamp))
    timestamp = timestamp[order]
    user = user[order]
    item = item[order]
    label = label[order]
    temporal_split = temporal_split[order]
    del ts_a, user_a, item_a, label_a, split_a

    num_items = len(items)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_items)
    n_val = max(1, round(num_items * 0.15))
    n_test = max(1, round(num_items * 0.15))
    item_split = np.zeros(num_items, dtype=np.int8)
    item_split[perm[:n_val]] = 1
    item_split[perm[n_val:n_val + n_test]] = 2
    cold_split = item_split[item]

    qids = [None] * num_items
    for qid, idx in items.items():
        qids[idx] = qid

    texts, contexts = [], []
    for qid in qids:
        detail = details.get(str(qid), {})
        texts.append(question_text(detail))
        routes = [str(x).replace("----", " > ") for x in (detail.get("kc_routes") or [])]
        merged = list(dict.fromkeys(routes + sorted(item_kc.get(qid, set()))))
        contexts.append({
            "problem_id": str(qid),
            "course_id": "XES3G5M",
            "exercise_id": "",
            "concepts": merged,
            "knowledge_type": None,
            "cognitive_dimension": None,
        })

    print(f"encoding {len(texts)} question texts via API...", flush=True)
    encoder = APITextEncoder.from_env(batch_size=32)
    features = np.asarray(encoder.encode(texts), dtype=np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "events.npz",
        user=user, item=item, timestamp=timestamp, label=label,
        temporal_split=temporal_split, cold_split=cold_split,
    )
    np.save(out_dir / "question_features.npy", features)
    with (out_dir / "question_text.jsonl").open("w", encoding="utf-8") as handle:
        for qid, text in zip(qids, texts):
            handle.write(json.dumps({"problem_id": str(qid), "text": text}, ensure_ascii=False) + "\n")
    write_json(out_dir / "question_context.json", contexts)
    write_json(out_dir / "mappings.json", {"users": list(users.keys()), "items": [str(q) for q in qids]})

    metadata = {
        "format_version": 2,
        "source": "XES3G5M",
        "split_protocol": "question_id_cold_split_70_15_15",
        "source_note": "question text + kc_routes + kc_routes_map concept mapping; timestamp ms->sec",
        "num_events": int(len(timestamp)),
        "num_users": len(users),
        "num_items": len(items),
        "semantic_dim": int(features.shape[1]),
        "positive_rate": float(label.mean()),
        "text_encoder": encoder.identifier,
        "timestamp_unit": "seconds",
        "n_dropped_missing_ts": int(n_missing_ts),
        "n_dropped_anomalous_ts": int(n_anomalous_ts),
        "n_rejected": int(n_rejected),
        "seed": seed,
        "split_counts": {
            "temporal": np.bincount(temporal_split, minlength=3).tolist(),
            "cold": np.bincount(cold_split, minlength=3).tolist(),
        },
        "item_split_counts": {
            "train": int((item_split == 0).sum()),
            "validation": int((item_split == 1).sum()),
            "test": int((item_split == 2).sum()),
        },
        "timestamp_span_days": float((timestamp.max() - timestamp.min()) / 86400.0),
        "source_sha256": {p.name: sha256_file(p) for p in (train_valid, test, questions_path, kc_map_path)},
    }
    write_json(out_dir / "metadata.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 42)
