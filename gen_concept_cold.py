import numpy as np, json, shutil, os


def concept_clusters(qc, depth):
    out = []
    for row in qc:
        s = set()
        for cc in (row.get("concepts") or []):
            cc = str(cc).strip()
            if ">" not in cc:
                continue
            parts = [x.strip() for x in cc.split(">")]
            if len(parts) >= depth:
                s.add(parts[depth - 1])
            else:
                s.add(parts[-1])
        if not s:
            for cc in (row.get("concepts") or []):
                cc = str(cc).strip()
                if cc:
                    s.add(cc.split(">")[-1].strip())
        out.append(s)
    return out


def make(src, dst, depth, seed=42):
    d = np.load(src + "/events.npz", allow_pickle=True)
    user = d["user"]; item = d["item"]; ts = d["timestamp"]
    label = d["label"]; temporal = d["temporal_split"]
    qc = json.load(open(src + "/question_context.json"))
    clusters = concept_clusters(qc, depth)

    all_c = sorted(set().union(*clusters))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(all_c))
    n = len(all_c)
    n_tr = int(n * 0.7)
    n_va = int(n * 0.15)
    train_c = set(all_c[i] for i in perm[:n_tr])
    val_c = set(all_c[i] for i in perm[n_tr:n_tr + n_va])
    test_c = set(all_c[i] for i in perm[n_tr + n_va:])

    item_split = np.zeros(len(clusters), dtype=np.int8)
    for i, s in enumerate(clusters):
        if s & test_c:
            item_split[i] = 2
        elif s & val_c:
            item_split[i] = 1
    cold = item_split[item]

    os.makedirs(dst, exist_ok=True)
    np.savez_compressed(dst + "/events.npz", user=user, item=item, timestamp=ts,
                        label=label, temporal_split=temporal, cold_split=cold)
    for f in ["question_features.npy", "mappings.json", "question_context.json"]:
        shutil.copy(src + "/" + f, dst + "/" + f)
    if os.path.exists(src + "/question_text.jsonl"):
        shutil.copy(src + "/question_text.jsonl", dst + "/question_text.jsonl")

    meta = json.load(open(src + "/metadata.json"))
    old_cold = meta.get("split_counts", {}).get("cold")
    old_temporal = meta.get("split_counts", {}).get("temporal")
    meta["split_protocol"] = "concept_cold_split_depth%d_70_15_15" % depth
    meta["concept_cold_note"] = "concept cluster = path segment %d, seed=%d; test concepts absent from train" % (depth, seed)
    meta["split_counts"] = {
        "cold": [int((cold == k).sum()) for k in (0, 1, 2)],
        "temporal": old_temporal,
    }
    if old_cold is not None:
        meta["split_counts"]["item_cold"] = old_cold
    meta["item_split_counts"] = {
        "train": int((item_split == 0).sum()),
        "validation": int((item_split == 1).sum()),
        "test": int((item_split == 2).sum()),
    }
    json.dump(meta, open(dst + "/metadata.json", "w"), ensure_ascii=False, indent=2)
    print("OK %s" % dst)
    print("  events cold_split train/val/test =", [int((cold == k).sum()) for k in (0, 1, 2)])
    print("  items train/val/test =", [int((item_split == k).sum()) for k in (0, 1, 2)])


make("data/processed/dbe_kt2_api_v2", "data/processed/dbe_kt2_conceptcold_api_v2", 1, 42)
make("data/processed/xes3g5m_itemcold_api_v2", "data/processed/xes3g5m_conceptcold_api_v2", 3, 42)
print("ALL_GENERATED")
