"""A stronger equal-GPU-time baseline: best-of-M finished videos, picked by our judge instead of GeoPhys++.

Pruning K of 8 and then picking with the judge equals the judge's top pick of all 8, at a cost of 8f + K(1-f) videos.

    python analysis/judge_baseline.py

Writes outputs/magi_4.5B/distill_4.5B_main/judge_baseline.txt
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT.parent / "external" / "GeoPhys"), str(PROJECT)]
from prune_early import early_signals as es
from geophys.ensemble import z_mad

MAIN = PROJECT / "outputs/magi_4.5B/distill_4.5B_main"
scores = pd.read_csv(MAIN / "per_video_scores.csv", index_col=0)
true = scores[scores.index.str.contains("perspective-center")].dropna().to_numpy()
rows = np.arange(66)
A = np.load(MAIN / "motion_grids_5s.npz")["attempts"][:, :, 1:24].astype(np.float32) / 255
maps, areas = A.sum(2), A.max(2) > 0.1
overlap, corr = np.zeros((66, 8, 8)), np.zeros((66, 8, 8))
for i in rows:
    for a, b in combinations(range(8), 2):
        overlap[i, a, b] = overlap[i, b, a] = (areas[i, a] & areas[i, b]).sum() / max((areas[i, a] | areas[i, b]).sum(), 1)
        corr[i, a, b] = corr[i, b, a] = es._corr(maps[i, a], maps[i, b])
area = areas.mean((2, 3))


def judge_pick(keep):
    keep = np.array(keep)
    if len(keep) == 1:
        return true[:, keep[0]]
    others = [[o for o in keep if o != k] for k in keep]
    tables = [np.stack([[m[i, k, others[j]].mean() for j, k in enumerate(keep)] for i in rows]) for m in (overlap, corr)]
    verdict = sum(np.nan_to_num(z_mad(t)) for t in (tables[0], area[:, keep], tables[1]))
    return true[rows, keep[verdict.argmax(1)]]


best_of = {m: np.mean([judge_pick(s) for s in combinations(range(8), m)], axis=0) for m in range(1, 9)}
f = float(open(MAIN / "comparison.txt").readline().split("first chunk = ")[1].split()[0])
curve = pd.read_csv(MAIN / "curve.csv")
rng = np.random.default_rng(0)
lines = ["best-of-M picked by the frozen judge: " + ", ".join(f"M={m} {best_of[m].mean():.2f}" for m in range(1, 9))]
for _, r in curve.iterrows():
    cost = r.cost_full_videos
    low_m = min(int(np.floor(cost)), 8)
    w = cost - low_m
    base = best_of[8] if low_m == 8 else (1 - w) * best_of[low_m] + w * best_of[low_m + 1]
    survivors_pick = r.pruned
    # recompute the pruned pick per scenario for the interval: judge's top-K, then GeoPhys++ (as compare_main.py)
    lines.append(f"keep {int(r.keep)} {r['mode']:7s} cost {cost:.2f} pruned {survivors_pick:.2f} vs judge best-of-M {base.mean():.2f}"
                 f"  difference {survivors_pick - base.mean():+.2f}")
(MAIN / "judge_baseline.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))


def interval(values):
    boot = [values[rng.integers(0, 66, 66)].mean() for _ in range(10000)]
    return np.percentile(boot, [2.5, 97.5])


for keep, label in ((1, "resume"), (1, "restart")):
    cost = 8 * f + keep * (1 - f) if label == "resume" else 8 * f + keep
    low_m, w = int(np.floor(cost)), cost - int(np.floor(cost))
    base = (1 - w) * best_of[low_m] + w * best_of[low_m + 1]
    diff = judge_pick(range(8)) - base
    low, high = interval(diff)
    line = f"keep 1 {label}: judge's pick minus judge best-of-{cost:.2f}  {diff.mean():+.2f} [{low:+.2f}, {high:+.2f}]"
    print(line)
    with open(MAIN / "judge_baseline.txt", "a") as out:
        out.write(line + "\n")
