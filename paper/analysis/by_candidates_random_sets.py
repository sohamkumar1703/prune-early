"""Table 3, random seed sets. The frozen judge on random subsets of N of the 16 seeds, for N = 2, 4, 8, 12, 16.

The same 200 random subsets are used for every scenario (N = 16 has one). The judge is re-run, unchanged, on
each subset. Gain = the judge's pick minus the subset mean, averaged over subsets, and the same for the oracle.
About 10 minutes on a CPU.

    python analysis/by_candidates_random_sets.py

Writes outputs/num_candidates/by_candidates_equal.txt and a cache of first-second motion grids.
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P))
from prune_early import frozen_judge as fj          # noqa: E402  (frozen, do not edit)

VIDEOS, OUT = P / "data/videos/distill_4.5B_16seeds", P / "outputs/num_candidates/distill_4.5B_16seeds"
SIZES, SUBSETS, N_BOOT = (2, 4, 8, 12, 16), 200, 10000

scores = pd.read_csv(OUT / "per_video_scores.csv", index_col=0)
scores.columns = scores.columns.astype(int)
scores = scores[scores.index.str.contains("perspective-center")].dropna()
assert scores.shape == (66, 16), scores.shape
true, scenarios = scores.to_numpy(), list(scores.index)

cache = OUT / "first_second_grids_16seeds.npy"
if cache.exists():
    grids = np.load(cache)
else:
    def one(s):
        return np.stack([fj.first_second_grids(next(VIDEOS.glob(f"*/120f/{s}/candidate_{k:03d}.mp4"))) for k in range(16)])
    grids = np.stack(Parallel(n_jobs=8)(delayed(one)(s) for s in scenarios))       # [66, 16, 24, 18, 32]
    np.save(cache, grids)

# check: on seeds 0-7 the grids give the main-run judge exactly
main_scores = np.stack([fj.score_from_grids(list(grids[i, :8])) for i in range(66)])
check = (true[np.arange(66), main_scores.argmax(1)] - true[:, :8].mean(1)).mean()
assert abs(check - 4.46) < 0.01, check

rng = np.random.default_rng(0)
lines = ["Frozen judge on MAGI-1 4.5B by number of candidates, every N measured the same way: 200 random subsets of",
         "N of the 16 seeds (one for N = 16), the same subsets for every scenario. Gain = judge pick minus random pick,",
         "averaged over subsets. 95% CI resampling experiments. 66 center scenarios.", "",
         f"{'N':>3}  {'gain':>7}  {'95% CI':>18}  {'oracle gain':>12}  {'share':>6}"]
for n in SIZES:
    if n == 16:
        subsets = [tuple(range(16))]
    else:
        subsets = [tuple(sorted(rng.choice(16, n, replace=False))) for _ in range(SUBSETS)]
    gain, oracle = np.zeros(66), np.zeros(66)
    for subset in subsets:
        idx = list(subset)
        for i in range(66):
            pick = idx[int(np.argmax(fj.score_from_grids(list(grids[i, idx]))))]
            gain[i] += true[i, pick] - true[i, idx].mean()
            oracle[i] += true[i, idx].max() - true[i, idx].mean()
    gain, oracle = gain / len(subsets), oracle / len(subsets)
    boot = np.random.default_rng(1)
    means = [gain[boot.integers(0, 66, 66)].mean() for _ in range(N_BOOT)]
    low, high = np.percentile(means, [2.5, 97.5])
    lines.append(f"{n:>3}  {gain.mean():+7.2f}  [{low:+6.2f}, {high:+6.2f}]  {oracle.mean():+12.2f}  {gain.mean() / oracle.mean():6.0%}")
    print(lines[-1], flush=True)
text = "\n".join(lines) + "\n"
(P / "outputs/num_candidates/by_candidates_equal.txt").write_text(text)
print(text)
