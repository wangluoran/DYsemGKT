import sys
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, "src")
from src.dysemkt.dataset import ProcessedData, TemporalHistoryDataset, compute_concept_stats
from src.dysemkt.model import RDSGKT

KEYS = ["item", "label", "student_item", "student_response", "student_delta", "student_mask",
        "same_question", "same_exercise", "concept_overlap", "question_response",
        "question_delta", "question_mask", "previous_gap", "global_stats"]


def diagnose(data_dir, run_dir, split_name, hist_len, total_hist, retrieval_cache, tag):
    data = ProcessedData(data_dir)
    split = data.cold_split if split_name == "cold" else data.temporal_split
    train_mask = split == 0
    data.log_delta_mean, data.log_delta_std = data.fit_time_statistics(train_mask)
    hc = np.load(data_dir / retrieval_cache, mmap_mode="r")
    gs = compute_concept_stats(data, train_mask)
    test_idx = np.flatnonzero(split == 2)
    rng = np.random.default_rng(0)
    sel = rng.choice(test_idx, size=min(8192, len(test_idx)), replace=False)
    ds = TemporalHistoryDataset(data, sel, total_hist, train_mask, global_stats=gs,
                                history_cache=hc, retrieval="hybrid")

    model = RDSGKT(torch.from_numpy(data.question_features), d_model=128,
                   max_history=total_hist, dropout=0.1, feature_mode="semantic",
                   ablation="none")
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    info = model.load_state_dict(sd, strict=False)
    print(f"\n[{tag}] split={split_name} n={len(sel)} load_missing={len(info.missing_keys)}", flush=True)
    model.eval().cuda()

    out = {k: [] for k in ["item", "g_student", "g_question", "s_norm", "q_norm", "cos", "logit", "gs_acc", "label"]}
    bs = 2048
    with torch.no_grad():
        for start in range(0, len(sel), bs):
            chunk = [ds[i] for i in range(start, min(start + bs, len(sel)))]
            batch = {k: torch.stack([c[k] for c in chunk]).cuda() for k in KEYS}
            Q = model._current_query(batch["item"]).unsqueeze(1)
            Qf = Q.squeeze(1)
            s_out = model._student_tower(Q, batch)
            q_out = model._question_tower(Q, batch)
            gates = model.tower_gate(torch.cat([s_out, q_out, Qf], dim=-1))
            logit = model(batch)
            out["item"].append(batch["item"].cpu().numpy())
            out["g_student"].append(gates[:, 0].cpu().numpy())
            out["g_question"].append(gates[:, 1].cpu().numpy())
            out["s_norm"].append(s_out.norm(dim=-1).cpu().numpy())
            out["q_norm"].append(q_out.norm(dim=-1).cpu().numpy())
            out["cos"].append(torch.nn.functional.cosine_similarity(s_out, q_out, dim=-1).cpu().numpy())
            out["logit"].append(logit.cpu().numpy())
            out["gs_acc"].append(batch["global_stats"][:, 0].cpu().numpy())
            out["label"].append(batch["label"].cpu().numpy())
    a = {k: np.concatenate(v) for k, v in out.items()}

    print("  gate 学生塔: mean=%.4f std=%.4f [%.3f, %.3f]"
          % (a["g_student"].mean(), a["g_student"].std(), a["g_student"].min(), a["g_student"].max()))
    print("  gate 题目塔: mean=%.4f std=%.4f [%.3f, %.3f]"
          % (a["g_question"].mean(), a["g_question"].std(), a["g_question"].min(), a["g_question"].max()))
    print("  ||student_out||=%.3f   ||question_out||=%.3f   cos(s,q)=%.3f"
          % (a["s_norm"].mean(), a["q_norm"].mean(), a["cos"].mean()))

    # 题内变异：同一题目的 question_out 范数差异 vs 全体差异
    items = a["item"]
    uniq, inv = np.unique(items, return_inverse=True)
    per_item_mean = np.zeros(len(uniq))
    within = np.zeros(len(uniq))
    for gi in range(len(uniq)):
        m = inv == gi
        if m.sum() > 1:
            per_item_mean[gi] = a["q_norm"][m].mean()
            within[gi] = a["q_norm"][m].std()
    ok = within > 0
    print("  question_out 题内标准差均值=%.4f  题间标准差=%.4f  (题间/题内=%.1f)"
          % (within[ok].mean() if ok.any() else -1, per_item_mean.std(),
             per_item_mean.std() / max(within[ok].mean(), 1e-6)))
    # 题目塔信息 = 全局难度统计的重复？
    print("  corr(题内均值||q_out||, 全局正确率)=%.3f"
          % np.corrcoef(per_item_mean, np.array([a["gs_acc"][items == u].mean() for u in uniq]))[0, 1])
    print("  corr(logit, gs_acc)=%.3f" % np.corrcoef(a["logit"], a["gs_acc"])[0, 1])


diagnose(Path("data/processed/xes3g5m_itemcold_api_v2"), Path("outputs/experiments/xes_abl_full"),
         "cold", 80, 120, "history_cache_hybrid_h80_s40.npy", "item-cold")
diagnose(Path("data/processed/xes3g5m_itemcold_api_v2"), Path("outputs/experiments/xes_tmp_full"),
         "temporal", 80, 120, "history_cache_hybrid_h80_s40.npy", "temporal")
