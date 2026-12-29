import numpy as np, json, sys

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

def stats(data_dir):
    d=np.load(f"{data_dir}/events.npz", allow_pickle=True)
    user=d["user"].astype(np.int64); item=d["item"].astype(np.int64); ts=d["timestamp"].astype(np.int64)
    qc=json.load(open(f"{data_dir}/question_context.json"))
    lv=leaves_of(qc)
    n=len(user)
    order=np.argsort(user, kind="stable")
    us=user[order]; its=item[order]; ts2=ts[order]
    gaps=[]; nusers=0
    start=0
    while start<n:
        end=start+1
        while end<n and us[end]==us[start]:
            end+=1
        nusers+=1
        last={}
        for p in range(start,end):
            for leaf in lv[its[p]]:
                lp=last.get(leaf)
                if lp is not None:
                    gaps.append(p-lp-1)
                last[leaf]=p
        start=end
    gaps=np.array(gaps, dtype=np.int64)
    dt=np.diff(ts2)
    z=float((dt==0).mean())
    print(f"### {data_dir.split('/')[-1]}")
    print(f"events={n} users={nusers}")
    print(f"adjacent dt==0 frac: {z:.4f}")
    if len(gaps):
        print(f"same-leaf-concept pairs={len(gaps)}")
        print(f"interleaving gap: median={np.median(gaps):.1f} mean={gaps.mean():.2f} p_le16={float((gaps<=16).mean()):.4f} p_le40={float((gaps<=40).mean()):.4f} p_le100={float((gaps<=100).mean()):.4f}")
    else:
        print("no same-concept pairs")

for dd in sys.argv[1:]:
    stats(dd)
