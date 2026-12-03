"""Does the consensus part of the judge simply prefer videos with little motion?

On the main run (66 center scenarios x 8 candidates, first second): the within-scenario Spearman correlation
between each consensus signal and the amount of motion, and how much the picked video moves compared with the
scenario average, for each consensus signal alone and for the frozen judge.

    python analysis/consensus_motion_check.py

Writes outputs/magi_4.5B/distill_4.5B_main/consensus_motion_check.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P))
from prune_early import frozen_judge as fj   # noqa: E402

s16 = pd.read_csv(P / "outputs/num_candidates/distill_4.5B_16seeds/per_video_scores.csv", index_col=0)
s16 = s16[s16.index.str.contains("perspective-center")].dropna()
true = s16.to_numpy()[:, :8]
grids = np.load(P / "outputs/num_candidates/distill_4.5B_16seeds/first_second_grids_16seeds.npy")[:, :8]
amount = grids[:, :, 1:].mean((2, 3, 4))                       # fraction of pixels moving, per candidate
raw = [fj.signals_from_grids(list(g)) for g in grids]
judge = np.stack([fj.score_from_grids(list(g)) for g in grids])
rows = np.arange(len(true))
lines = [f"4.5B main run, {len(true)} scenarios x 8. Mean moving fraction per candidate: {amount.mean():.4f}", ""]
for name, v in (("consensus_overlap", np.stack([r["consensus_overlap"] for r in raw])),
                ("consensus_corr", np.stack([r["consensus_corr"] for r in raw])), ("frozen judge", judge)):
    rho = np.nanmean([spearmanr(v[i], amount[i])[0] for i in rows if np.ptp(v[i]) > 0 and np.ptp(amount[i]) > 0])
    pick = v.argmax(1)
    ok = amount.mean(1) > 0
    ratio = amount[rows, pick][ok] / amount.mean(1)[ok]
    rank = np.array([(amount[i] < amount[i, pick[i]]).sum() for i in rows])   # 0 = least motion of the 8
    lines.append(f"{name:18s} Spearman with motion {rho:+.2f} | pick's motion / scenario mean {np.median(ratio):.2f} (median) "
                 f"| pick is the least-moving candidate in {np.mean(rank == 0):.0%} of scenarios (chance 12.5%)")
low = amount.argmin(1)
lines.append(f"\npicking the LEAST-moving candidate: gain {(true[rows, low] - true.mean(1)).mean():+.2f}")
text = "\n".join(lines) + "\n"
(P / "outputs/magi_4.5B/distill_4.5B_main/consensus_motion_check.txt").write_text(text)
print(text)
