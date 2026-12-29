
"""题目塔诊断：门控权重 / 题目塔输出方差 / 反事实屏蔽后的 AUC 变化"""
import json, sys, warnings
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from src.dysemkt.dataset import ProcessedData, TemporalHistoryDataset, compute_concept_stats
from src.dysemkt.model import RDSGKT
from src.dysemkt.engine import TrainConfig, set_seed

RUN = sys.argv[1]; N_BATCH = 40
rd = Path("outputs/experiments") / RUN
cfg = TrainConfig(**json.load(open(rd / "config.json")))
data = ProcessedData(Path(cfg.data_dir) if hasattr(cfg, "data_dir") and cfg.data_dir else Path("data/processed/xes3g5m_itemcold_api_v2"))
split = data.temporal_split if cfg.split == "temporal" else data.cold_split
train_mask = split == 0
data.log_delta_mean, data.log_delta_std = data.fit_time_statistics(train_mask)
gs = compute_concept_stats(data, train_mask)
cache_stem = f"history_cache_hybrid_h{cfg.history_length}_s{cfg.semantic_extra}.npy"
hc = np.load(Path("data/processed/xes3g5m_itemcold_api_v2") / cache_stem)
ds = TemporalHistoryDataset(data, np.flatnonzero(split == 1), cfg.history_length + cfg.semantic_extra,
                            train_mask.copy(), global_stats=gs, history_cache=hc, retrieval=cfg.retrieval)
loader = DataLoader(ds, batch_size=2048, shuffle=False, num_workers=4)
dev = torch.device("cuda")
model = RDSGKT(torch.from_numpy(data.question_features), d_model=cfg.d_model, dropout=cfg.dropout,
               max_history=cfg.history_length + cfg.semantic_extra, feature_mode=cfg.feature_mode,
               ablation=cfg.ablation, time_encoder=cfg.time_encoder).to(dev)
ck = torch.load(rd / "best.pt", map_location=dev, weights_only=False)
model.load_state_dict(ck["model"]); model.eval()

gate_vals, q_outs, s_outs = [], [], []
def hook(m, i, o): gate_vals.append(o.detach().cpu())
model.tower_gate.register_forward_hook(hook)

y_all, p_full, p_noq, p_qonly = [], [], [], []
has_hist = []; gstat0 = []
with torch.no_grad():
    for bi, b in enumerate(loader):
        if bi >= N_BATCH: break
        b = {k: v.to(dev) for k, v in b.items()}
        B = b["item"].shape[0]; Q = model._current_query(b["item"]).unsqueeze(1); Qf = Q.squeeze(1)
        s_out = model._student_tower(Q, b); q_out = model._question_tower(Q, b)
        gate_in = torch.cat([s_out, q_out, Qf], dim=-1); g = model.tower_gate(gate_in)
        q_outs.append(q_out.cpu()); s_outs.append(s_out.cpu())
        def pred(out):
            fused = g[:, 0:1] * s_out + g[:, 1:2] * out
            o = fused + model.residual_proj(model.question_features[b["item"]])
            gap = model._gap_features(b.get("previous_gap"))
            return model.predictor(torch.cat([o, Qf, o * Qf, gap], dim=-1)).squeeze(-1)
        y_all.append(b["label"].cpu())
        p_full.append(pred(q_out).cpu()); p_noq.append(pred(torch.zeros_like(q_out)).cpu())
        has_hist.append(b["question_mask"].bool().any(-1).float().cpu()); gstat0.append(b["global_stats"][:, 0].cpu())

y = torch.cat(y_all).numpy(); f = torch.cat(p_full).numpy(); nq = torch.cat(p_noq).numpy()
Qo = torch.cat(q_outs); So = torch.cat(s_outs); g = torch.cat(gate_vals); hh = torch.cat(has_hist).numpy(); gs0 = torch.cat(gstat0).numpy()
auc = lambda p: roc_auc_score(y, p)
print(f"== {RUN}  n={len(y)}")
print(f"gates  student={g[:,0].mean():.3f}±{g[:,0].std():.3f}  question={g[:,1].mean():.3f}±{g[:,1].std():.3f}")
print(f"tower output std (across batch, per-dim mean):  student={So.std(0).mean():.3f}  question={Qo.std(0).mean():.3f}")
print(f"question tower has-history rate = {hh.mean():.3f}")
print(f"AUC full            = {auc(f):.4f}")
print(f"AUC q_tower zeroed  = {auc(nq):.4f}   delta={auc(nq)-auc(f):+.4f}")
print(f"pred corr(full, noq) = {np.corrcoef(f, nq)[0,1]:.4f}")
print(f"corr(concept_avg_correct, label) = {np.corrcoef(gs0, y)[0,1]:+.4f}   |  std of concept stat = {gs0.std():.3f}")
# 残差通路是否承担了题目信息
with torch.no_grad():
    b = {k: v.to(dev) for k, v in next(iter(loader)).items()}
    r = model.residual_proj(model.question_features[b["item"]])
    print(f"residual_proj out norm={r.norm(dim=-1).mean():.2f}  vs fused≈{So.norm(dim=-1).mean():.2f}")
