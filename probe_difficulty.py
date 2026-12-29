
"""探针：题目难度是否(a)真实存在 (b)可从语义向量预测"""
import sys, warnings, numpy as np
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from src.dysemkt.dataset import ProcessedData
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

d = ProcessedData(Path("data/processed/xes3g5m_itemcold_api_v2"))
sp = d.temporal_split; tr = sp == 0; te = sp == 2
n_item = len(d.question_features)
# 1) 每题训练集正确率（temporal 划分下 test 题也在 train 出现过）
cnt = np.bincount(d.item[tr], minlength=n_item); cor = np.bincount(d.item[tr], weights=d.label[tr], minlength=n_item)
p_hat = np.where(cnt > 0, cor / np.maximum(cnt, 1), np.nan)
# 用 James-Stein 式收缩降低小样本噪声
k = 5.0; prior = d.label[tr].mean()
p_shr = (cor + k * prior) / (cnt + k)
lab_te = d.label[te]; it_te = d.item[te]
m = ~np.isnan(p_shr[it_te])
print(f"[a] temporal test 上：题级训练正确率 vs 作答标签  corr={np.corrcoef(p_shr[it_te[m]], lab_te[m])[0,1]:+.3f}  n={m.sum()}")
# 用正确率直接预测（AUC 上限参考，按题常数）
print(f"    直接用 p_shr 当预测：AUC={roc_auc_score(lab_te[m], p_shr[it_te[m]]):.4f}")
# 2) 语义向量 -> 难度：按题目划分 train/held-out
feat = d.question_features
valid = np.flatnonzero(cnt >= 10)
rng = np.random.RandomState(0); rng.shuffle(valid); cut = int(len(valid) * 0.8)
tr_i, ho_i = valid[:cut], valid[cut:]
y = np.log(np.clip(p_shr, 1e-3, 1 - 1e-3) / np.clip(1 - p_shr, 1e-3, 1 - 1e-3))
for alpha in (1.0, 10.0, 100.0):
    r = Ridge(alpha=alpha).fit(feat[tr_i], y[tr_i])
    pred = r.predict(feat[ho_i])
    r2 = 1 - np.mean((pred - y[ho_i]) ** 2) / np.var(y[ho_i])
    print(f"[b] Ridge(alpha={alpha:>5}) 语义->难度  held-out R2={r2:+.3f}  corr={np.corrcoef(pred, y[ho_i])[0,1]:+.3f}")
# 3) 题目在训练集里的样本量分布（决定冷启动题可用信息）
print(f"[c] 每题训练作答数分位数: {np.percentile(cnt[cnt>0],[10,25,50,75,90]).round(1)}  零作答题数={int((cnt==0).sum())}")
