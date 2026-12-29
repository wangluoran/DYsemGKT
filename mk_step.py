import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/root/DYsemGKT")
print("A", flush=True)
from src.dysemkt.dataset import ProcessedData
print("B", flush=True)
t=time.time(); data = ProcessedData(Path("/root/DYsemGKT/data/processed/xes3g5m_itemcold_shuffled_api_v2"))
print("C data", time.time()-t, flush=True)
s = data.cold_split
print("D split", s.shape, s.dtype, flush=True)
m = (s == 0)
print("E mask", int(m.sum()), flush=True)
t=time.time(); a,b = data.fit_time_statistics(m)
print("F stats", a, b, time.time()-t, flush=True)
t=time.time(); c = np.load("/root/DYsemGKT/data/processed/xes3g5m_itemcold_shuffled_api_v2/history_cache_semantic_h40.npy")
print("G cache", c.shape, c.dtype, time.time()-t, flush=True)
print("OK", flush=True)
