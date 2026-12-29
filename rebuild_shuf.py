
import numpy as np, json, shutil, os

SRC="/root/DYsemGKT/data/processed/xes3g5m_itemcold_api_v2"
DST="/root/DYsemGKT/data/processed/xes3g5m_itemcold_shuffled_api_v2"
SEED=42
os.makedirs(DST, exist_ok=True)

z=np.load(os.path.join(SRC,"events.npz"))
user=z["user"]; item=z["item"].copy(); ts=z["timestamp"]; label=z["label"].copy()
cold=z["cold_split"]; temporal=z["temporal_split"]

print("global ts non-decreasing:", bool(np.all(np.diff(ts)>=0)))

# 按用户分组后的位置索引（组内按时间）
order_user=np.lexsort((ts,user))
bnd=np.flatnonzero(np.diff(user[order_user]))+1
starts=np.concatenate([[0],bnd]); ends=np.concatenate([bnd,[len(user)]])

rng=np.random.default_rng(SEED)
new_item=item.copy(); new_label=label.copy()
for s,e in zip(starts,ends):
    idx=order_user[s:e]                # 该用户的事件位置（时间序）
    p=rng.permutation(len(idx))
    new_item[idx]=item[idx][p]         # 把该用户的题目多重集重排到自己的时间槽
    new_label[idx]=label[idx][p]

# 重算 cold_split（按题目归属）
n_items=int(item.max())+1
item_split=np.zeros(n_items,dtype=np.int8)
item_split[item]=cold
new_cold=item_split[new_item].astype(np.int8)

# 保持全局时间序（原文件顺序）
np.savez_compressed(os.path.join(DST,"events.npz"),
    user=user,item=new_item,timestamp=ts,label=new_label,
    temporal_split=temporal,cold_split=new_cold)
for f in ["mappings.json","question_context.json","question_features.npy","question_text.jsonl"]:
    shutil.copy2(os.path.join(SRC,f),os.path.join(DST,f))

meta=json.load(open(os.path.join(SRC,"metadata.json")))
meta["split_protocol"]="question_id_cold_split_70_15_15__within_user_item_permutation"
meta["shuffle_seed"]=SEED
meta["shuffle_note"]=("Within each user, the multiset of (item,label) pairs is permuted across that "
                      "user's own timestamp slots. Global chronological order, timestamp marginals, "
                      "user activity rhythm and per-user concept prior are preserved; only the "
                      "concept-time adjacency (clustering) is destroyed.")
meta["split_counts"]["cold"]=[int((new_cold==0).sum()),int((new_cold==1).sum()),int((new_cold==2).sum())]
json.dump(meta,open(os.path.join(DST,"metadata.json"),"w"),indent=2,ensure_ascii=False)

# 校验
zz=np.load(os.path.join(DST,"events.npz"))
print("check global ts:",bool(np.all(np.diff(zz["timestamp"])>=0)))
print("cold counts:",meta["split_counts"]["cold"])

# 邻接诊断
ctx=json.load(open(os.path.join(SRC,"question_context.json")))
voc={}; carr=np.full(n_items,-1,dtype=np.int64)
for i,row in enumerate(ctx):
    v=row.get("concepts"); v=v[0] if isinstance(v,(list,tuple)) and v else ("" if isinstance(v,(list,tuple)) else str(v))
    if v not in voc: voc[v]=len(voc)
    carr[i]=voc[v]

def rate(u,it,ce,K=16):
    n=len(u); hi=np.zeros(n,bool); hc=np.zeros(n,bool)
    for k in range(1,K+1):
        su=np.zeros(n,bool); su[k:]=u[k:]==u[:-k]
        a=np.zeros(n,bool); a[k:]=it[k:]==it[:-k]
        b=np.zeros(n,bool); b[k:]=ce[k:]==ce[:-k]
        hi|=(su&a); hc|=(su&b)
    return hi.mean(),hc.mean()

for tag,ii,cc in [("ORIGINAL",item,cold),("SHUFFLED",new_item,new_cold)]:
    ri,rc=rate(user,ii,carr[ii])
    print(f"{tag}: item_repeat@16={ri:.4f} concept_repeat@16={rc:.4f}")
