
import json, sys, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "/root/DYsemGKT")
from src.dysemkt.dataset import ProcessedData, TemporalHistoryDataset, compute_global_stats, compute_concept_stats
from src.dysemkt.engine import evaluate, TrainConfig
from src.dysemkt.model import RDSGKT

RUN = Path("/root/DYsemGKT/outputs/experiments/xes_shuf_nt_semantic40")
cfg_dict = json.load(open(RUN / "config.json"))
print("config:", cfg_dict, flush=True)
cfg = TrainConfig(**{k: v for k, v in cfg_dict.items() if k in TrainConfig.__dataclass_fields__})
cfg.device = "cpu"
cfg.num_workers = 8

t0 = time.time()
data = ProcessedData(Path("/root/DYsemGKT/data/processed/xes3g5m_itemcold_shuffled_api_v2"))
print(f"data loaded {time.time()-t0:.0f}s", flush=True)
split = data.cold_split
train_mask = split == 0
data.log_delta_mean, data.log_delta_std = data.fit_time_statistics(train_mask)

cache = np.load("/root/DYsemGKT/data/processed/xes3g5m_itemcold_shuffled_api_v2/history_cache_semantic_h40.npy")
print("cache", cache.shape, flush=True)

from src.dysemkt.dataset import compute_global_stats, compute_concept_stats
if getattr(cfg, "global_stats_mode", "concept") == "concept":
    gs = compute_concept_stats(data, train_mask)
else:
    gs = compute_global_stats(data, train_mask)

allowed = train_mask.copy()
total_history = cfg.history_length
ds_test = TemporalHistoryDataset(data, np.flatnonzero(split == 2), total_history, allowed,
                                 global_stats=gs, history_cache=cache, retrieval=cfg.retrieval)
ds_train = TemporalHistoryDataset(data, np.flatnonzero(split == 0)[:200000], total_history, allowed,
                                  global_stats=gs, history_cache=cache, retrieval=cfg.retrieval)
loader_test = DataLoader(ds_test, batch_size=cfg.batch_size, shuffle=False, num_workers=8)
loader_train = DataLoader(ds_train, batch_size=cfg.batch_size, shuffle=True, num_workers=8)
print(f"datasets test={len(ds_test)}", flush=True)

model = RDSGKT(torch.from_numpy(data.question_features), d_model=cfg.d_model,
               dropout=cfg.dropout, max_history=total_history,
               feature_mode=cfg.feature_mode, ablation=cfg.ablation,
               time_encoder=cfg.time_encoder)
ck = torch.load(RUN / "best.pt", map_location="cpu")
sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
missing = model.load_state_dict(sd, strict=False)
print("loaded ckpt; missing:", len(missing.missing_keys), "unexpected:", len(missing.unexpected_keys), flush=True)

# --- CPU 吞吐探测：50 个训练 step ---
import torch.nn as nn
opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
crit = nn.BCEWithLogitsLoss()
model.train()
n, t1 = 0, time.time()
for batch in loader_train:
    opt.zero_grad()
    logits = model(batch)
    loss = crit(logits, batch["label"].float())
    loss.backward()
    opt.step()
    n += 1
    if n == 10:
        t1 = time.time()
    if n >= 60:
        break
dt = time.time() - t1
print(f"CPU train throughput: {50/dt:.2f} batch/s  ({dt:.1f}s for 50 steps, batch={cfg.batch_size})", flush=True)

# --- 测试集评估 ---
model.eval()
t2 = time.time()
res = evaluate(model, loader_test, torch.device("cpu"))
print("TEST:", json.dumps(res, indent=2), flush=True)
print(f"eval took {time.time()-t2:.0f}s", flush=True)
