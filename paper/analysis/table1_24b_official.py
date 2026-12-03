"""Table 1, MAGI-1 24B column, graded with the official Physics-IQ Verified scorer. Every judge's pick is the
same as before, only the scores used to grade the picks change. As a check, each row is first recomputed with
GeoPhys's released scores.

    python analysis/table1_24b_official.py

Writes outputs/magi_24B/table1_24b_official.txt
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(P.parent / "external" / "GeoPhys"), str(P)]
from geophys.ensemble import fuse                       # noqa: E402
from prune_early import frozen_judge as fj              # noqa: E402  (unchanged)

released = pd.read_csv(P.parent / "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv")
scen = list(released.scenario_id)
graders = {"GeoPhys released": released.iloc[:, 1:17].to_numpy(float)}
official = pd.read_csv(P / "outputs/magi_24B/magi24b/per_video_scores.csv", index_col=0)
official.columns = official.columns.astype(int)
graders["official"] = official.loc[scen, list(range(16))].to_numpy(float)
assert not np.isnan(graders["official"]).any()

grids = np.load(P / "outputs/signals_24B/first_second_grids_24b_exact.npy")
raw = [fj.signals_from_grids(list(g)) for g in grids]
config = json.load(open(P.parent / "external/GeoPhys/configs/geophys_plusplus_physicsiq.json"))
members = np.load(P / "outputs/signals_24B/geophys_members_by_time.npz")["members"]       # [1, 1.5, 2, 2.5, 3, 4, 5] s
surprise = np.stack([np.load(P / f"outputs/vjepa_surprise/surprise/{s}.npz")["mean"][:, :2].mean(1) for s in scen])
vs2 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(P / "outputs/videoscore2/scores/magi24b_shard*.csv")))]).drop_duplicates("clip")
vs2 = vs2.pivot(index="scenario_id", columns="run", values="physics_expected").loc[scen].to_numpy(float).round(3)
vs2 = vs2 + 1e-6 * np.random.default_rng(0).standard_normal(vs2.shape)   # ties broken at random, as in analysis/videoscore2_judge.py

picks = {  # column index of the picked candidate per scenario
    "V-JEPA 2 surprise": surprise.argmin(1),
    "VideoScore2": vs2.argmax(1),
    "Most motion": np.array([r["area"].argmax() for r in raw]),
    "Consensus overlap": np.array([r["consensus_overlap"].argmax() for r in raw]),
    "Consensus correlation": np.array([r["consensus_corr"].argmax() for r in raw]),
    "GeoPhys++, 1 s": np.asarray(fuse(list(members[0]), config["fusion"])).argmin(1),
    "GeoPhys++, full 5 s": np.asarray(fuse(list(members[-1]), config["fusion"])).argmin(1),
    "Our judge": np.array([fj.score_from_grids(list(g)).argmax() for g in grids]),
}
rows = np.arange(len(scen))
lines = [f"{'pick':24s} " + " ".join(f"{g:>18s}" for g in graders)]
lines.append(f"{'Random':24s} " + " ".join(f"{t.mean():18.2f}" for t in graders.values()))
for name, idx in picks.items():
    lines.append(f"{name:24s} " + " ".join(f"{t[rows, idx].mean():18.2f}" for t in graders.values()))
lines.append(f"{'Oracle':24s} " + " ".join(f"{t.max(1).mean():18.2f}" for t in graders.values()))
text = "Table 1, MAGI-1 24B (198 scenarios x 16 candidates), same picks graded two ways.\n" + "\n".join(lines) + "\n"
(P / "outputs/magi_24B/table1_24b_official.txt").write_text(text)
print(text)
