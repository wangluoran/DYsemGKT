
import numpy as np, json

def leaves_of(qc):
    out=[]
    for row in qc:
        s=set()
        for cc in (row.get("concepts") or []):
            cc=str(cc).strip()
            if cc:
                s.add(cc.split(">")[-1].strip())
        out.append(s)
    return out

def concept_cold(data_dir):
    d=np.load(f"{data_dir}/events.npz", allow_pickle=True)
    item=d["item"].astype(np.int64); split=d["cold_split"].astype(np.int64)
    qc=json.load(open(f"{data_dir}/question_context.json"))
    lv=leaves_of(qc)
    train_items=set(np.unique(item[split==0]))
    test_items=set(np.unique(item[split==2]))
    train_concepts=set()
    for it in train_items:
        train_concepts |= lv[it]
    n_test=len(test_items); n_full=0; n_partial=0; overlap=[]
    test_concept_total=set()
    for it in test_items:
        cs=lv[it]
        test_concept_total |= cs
        if not cs:
            n_full+=1; continue
        seen=cs & train_concepts
        overlap.append(len(seen)/len(cs))
        if not seen: n_full+=1
        if len(seen)<len(cs): n_partial+=1
    print(f"### {data_dir.split('/')[-1]}")
    print(f"train_items={len(train_items)} test_items={n_test} train_leaf_concepts={len(train_concepts)}")
    print(f"测试题全概念冷启动(所有叶子概念都不在训练集): {n_full}/{n_test} = {n_full/n_test:.4f}")
    print(f"测试题部分概念冷启动(至少一个叶子概念不在训练集): {n_partial}/{n_test} = {n_partial/n_test:.4f}")
    if overlap:
        print(f"测试题叶子概念在训练集出现比例: 均值={np.mean(overlap):.4f} 中位={np.median(overlap):.4f}")

for dd in ["data/processed/dbe_kt2_api_v2","data/processed/xes3g5m_itemcold_api_v2"]:
    concept_cold(dd)
