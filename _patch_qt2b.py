
from pathlib import Path
root = Path("/home/ubuntu/rhr/projects/DYsemGKT")
p = root / "src/dysemkt/engine.py"; s = p.read_text()
old = "from .dataset import ProcessedData, TemporalHistoryDataset, build_history_cache, compute_global_stats, compute_concept_stats"
assert s.count(old) == 1
s = s.replace(old, "from .dataset import ProcessedData, TemporalHistoryDataset, build_history_cache, compute_global_stats, compute_concept_stats, compute_item_difficulty")
p.write_text(s); print("engine import patched")

p = root / "src/dysemkt/cli.py"; s = p.read_text()
old = '    fit.add_argument("--num-neighbors", type=int)\n'
assert s.count(old) == 1
s = s.replace(old, old + '    fit.add_argument("--question-tower", choices=["v1", "v2"])\n    fit.add_argument("--difficulty-weight", type=float)\n')
p.write_text(s); print("cli patched")
