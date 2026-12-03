"""Q6 preview: the frozen judge on the 4.5B side views with the seeds finished so far (0-4, all 132 scenarios),
next to the center views at the same N. The judge is rerun on exactly those 5 candidates. No tuning.

    python archive/explorations/sides_n5.py

Writes outputs/side_cameras/sides_n5.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

P = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P))
from prune_early import frozen_judge as fj   # noqa: E402  (unchanged)

SEEDS, N_BOOT = list(range(5)), 10000
side = pd.read_csv(P / "outputs/side_cameras/distill_4.5B_sides/per_video_scores.csv", index_col=0)
side.columns = side.columns.astype(int)
side = side[SEEDS].dropna()
paths = {(p.parent.name, int(p.stem.split("_")[1])): p
         for p in (P / "data/videos/distill_4.5B_sides").glob("*/120f/*/candidate_*.mp4")}
judge = np.array(Parallel(n_jobs=6)(delayed(fj.score)([paths[(s, k)] for k in SEEDS]) for s in side.index))

center = pd.read_csv(P / "outputs/num_candidates/distill_4.5B_16seeds/per_video_scores.csv", index_col=0)
center.columns = center.columns.astype(int)
center = center[center.index.str.contains("perspective-center")][SEEDS].dropna()
grids = np.load(P / "outputs/num_candidates/distill_4.5B_16seeds/first_second_grids_16seeds.npy")
order = list(pd.read_csv(P / "outputs/num_candidates/distill_4.5B_16seeds/per_video_scores.csv", index_col=0)
             .pipe(lambda d: d[d.index.str.contains("perspective-center")].dropna()).index)
center_judge = np.array([fj.score_from_grids(list(grids[order.index(s), :5])) for s in center.index])


def row(label, table, verdict):
    true = table.to_numpy()
    pick = true[np.arange(len(true)), verdict.argmax(1)]
    gain = pick - true.mean(1)
    exp = np.array([s.split("_", 2)[2] for s in table.index])
    groups = [np.where(exp == e)[0] for e in np.unique(exp)]
    rng = np.random.default_rng(0)
    boot = [np.concatenate([gain[groups[g]] for g in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(N_BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return (f"{label:8s} {len(true):4d}  random {true.mean():6.2f}  judge {pick.mean():6.2f}  oracle {true.max(1).mean():6.2f}"
            f"  gain {gain.mean():+.2f} [{low:+.2f}, {high:+.2f}]")


views = np.array([s.split("_")[1].split("-")[1] for s in side.index])
lines = ["Frozen judge, MAGI-1 4.5B, seeds 0-4 (N = 5), first second. Scenarios, random, judge pick, oracle, gain (95% CI)."]
for v in ("left", "right"):
    lines.append(row(v, side[views == v], judge[views == v]))
lines.append(row("center", center, center_judge))
lines.append(row("sides", side, judge))
text = "\n".join(lines) + "\n"
(P / "outputs/side_cameras/sides_n5.txt").write_text(text)
print(text)
