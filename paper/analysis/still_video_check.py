"""Do the judges in Table 1 prefer videos that barely move? On the main run (66 center scenarios x 8 candidates).

For each judge: the within-scenario Spearman correlation with the amount of first-second motion, how often it picks
the least-moving candidate (chance is 12.5%), how much its pick moves relative to the scenario mean, and its gain.

    python analysis/still_video_check.py

Writes outputs/magi_4.5B/distill_4.5B_main/still_video_check.txt
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

P = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(P.parent / "external" / "GeoPhys"), str(P)]
from geophys.ensemble import fuse                   # noqa: E402
from prune_early import frozen_judge as fj          # noqa: E402

MAIN = P / "outputs/magi_4.5B/distill_4.5B_main"
s16 = pd.read_csv(P / "outputs/num_candidates/distill_4.5B_16seeds/per_video_scores.csv", index_col=0)
s16 = s16[s16.index.str.contains("perspective-center")].dropna()
scen, true = list(s16.index), s16.to_numpy()[:, :8]
grids = np.load(P / "outputs/num_candidates/distill_4.5B_16seeds/first_second_grids_16seeds.npy")[:, :8]
amount = grids[:, :, 1:].mean((2, 3, 4))
raw = [fj.signals_from_grids(list(g)) for g in grids]
config = json.load(open(P.parent / "external/GeoPhys/configs/geophys_plusplus_physicsiq.json"))
gp_rows = list(pd.read_csv(MAIN / "geophys_scores.csv", index_col=0).index)
order = [gp_rows.index(s) for s in scen]
vs2 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(P / "outputs/videoscore2/scores/magi45_shard*.csv")))]).drop_duplicates("clip")
vs2 = vs2.pivot(index="scenario_id", columns="run", values="physics_expected").loc[scen, list(range(8))].to_numpy(float).round(3)
vs2 = vs2 + 1e-6 * np.random.default_rng(0).standard_normal(vs2.shape)
trajan = pd.read_csv(P / "outputs/trajan/trajan_45b.csv").pivot(index="scenario", columns="seed", values="aj").loc[scen, list(range(8))].to_numpy()

verdicts = {  # higher = keep
    "V-JEPA 2 surprise, 1 s": -np.stack([np.load(MAIN / f"vjepa_surprise/{s}.npz")["mean"][:, :2].mean(1) for s in scen]),
    "VideoScore2, 1 s": vs2,
    "GeoPhys++, 1 s": -np.asarray(fuse(list(np.load(MAIN / "geophys_members_1s.npy")), config["fusion"]))[order],
    "GeoPhys++, full 5 s": -pd.read_csv(MAIN / "geophys_scores.csv", index_col=0).loc[scen].to_numpy(),
    "TRAJAN, 1 s": trajan,
    "Proprio-style, 1 s": -pd.read_csv(P / "outputs/proprio/proprio_scores.csv", index_col=0).loc[scen].to_numpy(),
    "Most motion (area)": np.stack([r["area"] for r in raw]),
    "Consensus overlap": np.stack([r["consensus_overlap"] for r in raw]),
    "Consensus correlation": np.stack([r["consensus_corr"] for r in raw]),
    "Our judge": np.stack([fj.score_from_grids(list(g)) for g in grids]),
    "Oracle (true score)": true,
}
rows = np.arange(len(scen))
ok = amount.mean(1) > 0
lines = ["Still-video check, MAGI-1 4.5B, 66 center scenarios x 8 candidates, motion = first-second moving fraction.", "",
         f"{'judge':24s} {'Spearman w/ motion':>18s} {'picks stillest':>15s} {'pick motion/mean':>17s} {'gain':>7s}"]
for name, v in verdicts.items():
    rho = np.nanmean([spearmanr(v[i], amount[i])[0] for i in rows if np.ptp(amount[i]) > 0 and np.ptp(v[i]) > 0])
    pick = v.argmax(1)
    stillest = np.mean([(amount[i] < amount[i, pick[i]]).sum() == 0 for i in rows])
    ratio = np.median(amount[rows, pick][ok] / amount.mean(1)[ok])
    gain = (true[rows, pick] - true.mean(1)).mean()
    lines.append(f"{name:24s} {rho:+18.2f} {stillest:15.0%} {ratio:17.2f} {gain:+7.2f}")
lines.append(f"\nalways the least-moving candidate: gain {(true[rows, amount.argmin(1)] - true.mean(1)).mean():+.2f}")
text = "\n".join(lines) + "\n"
(MAIN / "still_video_check.txt").write_text(text)
print(text)
