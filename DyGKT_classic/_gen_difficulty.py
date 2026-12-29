
"""为 DIMKT 生成题目/知识点难度等级（0-100，100 最难），只用训练集统计，避免泄漏。"""
import numpy as np, pandas as pd
for ds in ["xes3g5m_cold", "xes3g5m_temporal"]:
    df = pd.read_csv(f"processed_data/{ds}/ml_{ds}.csv")
    sp = np.load(f"processed_data/{ds}/cold_split.npz")["cold_split"]
    node_feat = np.load(f"processed_data/{ds}/ml_{ds}_node.npy", allow_pickle=True)
    n_nodes = node_feat.shape[0]
    n_skills = int(node_feat[:, 0].max()) + 1
    tr = df[sp == 0]
    # 题目难度：1 - 训练集正确率，离散到 0-100；无训练作答的题取 50（中性）
    g = tr.groupby("i")["label"].agg(["mean", "count"])
    node_diff = np.full(n_nodes, 50, dtype=np.int32)
    node_diff[g.index.values] = np.clip(np.rint((1.0 - g["mean"].values) * 100), 0, 100).astype(np.int32)
    # 知识点难度：同一知识点下所有作答的正确率
    tr = tr.assign(skill=node_feat[tr["i"].values, 0].astype(np.int64))
    gs = tr.groupby("skill")["label"].agg(["mean", "count"])
    skill_diff = np.full(max(n_skills, n_nodes), 50, dtype=np.int32)
    skill_diff[gs.index.values] = np.clip(np.rint((1.0 - gs["mean"].values) * 100), 0, 100).astype(np.int32)
    np.save(f"processed_data/{ds}/ml_{ds}_node_diff.npy", node_diff)
    np.save(f"processed_data/{ds}/ml_{ds}_skill_diff.npy", skill_diff)
    seen = (node_diff != 50).sum()
    print(f"{ds}: nodes={n_nodes} skills={n_skills} train_rows={len(tr)} "
          f"题有训练记录={seen} ({seen/n_nodes:.1%}) | node_diff mean={node_diff.mean():.1f} "
          f"skill_diff[:n_skills] mean={skill_diff[:n_skills].mean():.1f}")
