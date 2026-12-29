from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

from src.dysemkt.text import APITextEncoder
from src.dysemkt.io import sha256_file, write_json


def parse_values(value: str):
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
        parts.append("知识点路径：" + "；".join(str(x) for x in routes))
    return "\n".join(parts) or "题目 " + str(detail.get("id", ""))


def read_sequences(path: Path, split_code: int, users, items, rows, question_ids):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for record in csv.DictReader(handle):
            uid_raw = str(record.get("uid") or "").strip()
            questions = parse_values(record.get("questions", ""))
            responses = parse_values(record.get("responses", ""))
            timestamps = parse_values(record.get("timestamps", ""))
            concepts = parse_values(record.get("concepts", ""))
            n = min(len(questions), len(responses), len(timestamps))
            if not uid_raw or n == 0:
                continue
            uid = users.setdefault(uid_raw, len(users))
            for i in range(n):
                qid = questions[i]
                if qid in {"", "-1"} or responses[i] not in {"0", "1"}:
                    continue
                try:
                    ts = int(float(timestamps[i]))
                except ValueError:
                    continue
                item = items.setdefault(qid, len(items))
                kc = concepts[i] if i < len(concepts) else ""
                rows.append((ts, uid, item, int(responses[i]), split_code, kc, qid))
                question_ids.add(qid)


def main(raw: Path, out: Path):
    train_valid = raw / "train_valid_sequences.csv"
    test = raw / "test.csv"
    questions_path = raw / "questions.json"
    if not train_valid.exists() or not test.exists() or not questions_path.exists():
        raise FileNotFoundError("expected train_valid_sequences.csv, test.csv, questions.json")
    details = json.loads(questions_path.read_text(encoding="utf-8"))
    users, items, rows, question_ids = {}, {}, [], set()
    # Official fold 0 is validation; folds 1-4 are training.
    with train_valid.open("r", encoding="utf-8-sig", newline="") as handle:
        for record in csv.DictReader(handle):
            fold = int(record.get("fold", "0"))
            split_code = 1 if fold == 0 else 0
            uid_raw = str(record.get("uid") or "").strip()
            qs, ys, ts = parse_values(record.get("questions", "")), parse_values(record.get("responses", "")), parse_values(record.get("timestamps", ""))
            cs = parse_values(record.get("concepts", ""))
            n = min(len(qs), len(ys), len(ts))
            if not uid_raw: continue
            uid = users.setdefault(uid_raw, len(users))
            for i in range(n):
                if qs[i] in {"", "-1"} or ys[i] not in {"0", "1"}: continue
                try: timestamp = int(float(ts[i]))
                except ValueError: continue
                qid = qs[i]; item = items.setdefault(qid, len(items))
                kc = cs[i] if i < len(cs) else ""
                rows.append((timestamp, uid, item, int(ys[i]), split_code, kc, qid)); question_ids.add(qid)
    # Test students are isolated from train/validation histories.
    read_sequences(test, 2, users, items, rows, question_ids)
    rows.sort(key=lambda r: (r[0], r[1]))
    qids = [None] * len(items)
    for qid, idx in items.items(): qids[idx] = qid
    texts, contexts = [], []
    for qid in qids:
        detail = details.get(str(qid), {})
        text = question_text(detail)
        texts.append(text)
        routes = detail.get("kc_routes") or []
        contexts.append({"problem_id": str(qid), "course_id": "XES3G5M", "exercise_id": "", "concepts": [str(x) for x in routes], "knowledge_type": None, "cognitive_dimension": None})
    encoder = APITextEncoder.from_env(batch_size=32)
    features = np.asarray(encoder.encode(texts), dtype=np.float32)
    user = np.asarray([r[1] for r in rows], dtype=np.int64)
    item = np.asarray([r[2] for r in rows], dtype=np.int64)
    timestamp = np.asarray([r[0] for r in rows], dtype=np.int64)
    label = np.asarray([r[3] for r in rows], dtype=np.float32)
    split = np.asarray([r[4] for r in rows], dtype=np.int8)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "events.npz", user=user, item=item, timestamp=timestamp, label=label, temporal_split=split, cold_split=split)
    np.save(out / "question_features.npy", features)
    (out / "question_text.jsonl").write_text("".join(json.dumps({"problem_id": str(q), "text": t}, ensure_ascii=False) + "\n" for q, t in zip(qids, texts)), encoding="utf-8")
    write_json(out / "question_context.json", contexts)
    write_json(out / "mappings.json", {"users": list(users.keys()), "items": [str(q) for q in qids]})
    metadata = {"format_version": 2, "source": "XES3G5M", "split_protocol": "official_student_folds_fold0_validation_test_students_test", "source_note": "question text and knowledge-point routes from metadata/questions.json", "num_events": len(rows), "num_users": len(users), "num_items": len(items), "semantic_dim": int(features.shape[1]), "positive_rate": float(label.mean()), "text_encoder": encoder.identifier, "split_counts": {"train": int((split == 0).sum()), "validation": int((split == 1).sum()), "test": int((split == 2).sum())}, "source_sha256": {p.name: sha256_file(p) for p in (train_valid, test, questions_path)}}
    write_json(out / "metadata.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
