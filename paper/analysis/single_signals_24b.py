"""Table 1, MAGI-1 24B column. The single-signal picks and the frozen judge, from the first second of each
released MAGI-1 24B candidate. The motion is read from the videos exactly as the judge reads it.

    python analysis/single_signals_24b.py

Writes outputs/signals_24B/single_signals_24b.txt and a cache of motion grids.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P))
from prune_early import frozen_judge as fj   # noqa: E402  (unchanged)

table = pd.read_csv(P.parent / "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv")
scen, true = list(table.scenario_id), table.iloc[:, 1:17].to_numpy(float)
VIDEOS = P / "data/geophys-candidates/videos/candidates"
cache = P / "outputs/signals_24B/first_second_grids_24b_exact.npy"
if cache.exists():
    grids = np.load(cache)
else:
    paths = [VIDEOS / s / f"candidate_{c:03d}.mp4" for s in scen for c in range(16)]
    grids = np.stack(Parallel(n_jobs=6, batch_size=16)(delayed(fj.first_second_grids)(p) for p in paths))
    grids = grids.reshape(len(scen), 16, *grids.shape[1:]).astype(np.float32)
    np.save(cache, grids)

raw = [fj.signals_from_grids(list(g)) for g in grids]
rows = np.arange(len(scen))
lines = [f"MAGI-1 24B, 198 scenarios x 16 candidates, first second. random {true.mean():.2f}, oracle {true.max(1).mean():.2f}"]
for label, name in (("most motion (area)", "area"), ("consensus overlap", "consensus_overlap"),
                    ("consensus correlation", "consensus_corr")):
    v = np.stack([r[name] for r in raw])
    pick = true[rows, v.argmax(1)]
    lines.append(f"{label:24s} pick {pick.mean():6.2f}   gain {(pick - true.mean(1)).mean():+.2f}")
judge = np.stack([fj.score_from_grids(list(g)) for g in grids])
pick = true[rows, judge.argmax(1)]
lines.append(f"{'frozen judge':24s} pick {pick.mean():6.2f}   gain {(pick - true.mean(1)).mean():+.2f}   (Table 1: 56.91)")
text = "\n".join(lines) + "\n"
(P / "outputs/signals_24B/single_signals_24b.txt").write_text(text)
print(text)
