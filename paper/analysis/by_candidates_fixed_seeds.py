"""Table 3, fixed seeds. The frozen judge with 2, 4, 8, 12 and 16 MAGI-1 4.5B candidates (seeds 0 to N-1).

The judge compares candidates with each other, so it is re-run, unchanged, on each seed subset.
Gain = the judge's pick minus a random pick (the subset mean), with 95% intervals that resample experiments.
The 8-candidate row reproduces the main result (+4.46).

    python analysis/make_16seed_folder.py          # once, links seeds 0-15 into one folder
    python analysis/by_candidates_fixed_seeds.py

Writes outputs/num_candidates/by_candidates.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P))
from prune_early import frozen_judge as fj          # noqa: E402  (frozen, do not edit)

VIDEOS, OUT = P / "data/videos/distill_4.5B_16seeds", P / "outputs/num_candidates/distill_4.5B_16seeds"
SUBSETS, N_BOOT = (2, 4, 8, 12, 16), 10000


def interval(values, experiments, rng):
    groups = [np.where(experiments == e)[0] for e in sorted(set(experiments))]
    boot = [values[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].mean()
            for _ in range(N_BOOT)]
    return np.percentile(boot, [2.5, 97.5])


scores = pd.read_csv(OUT / "per_video_scores.csv", index_col=0)
scores.columns = scores.columns.astype(int)
scores = scores[scores.index.str.contains("perspective-center")].dropna()
assert scores.shape == (66, 16), scores.shape
true = scores.to_numpy()
experiments = np.array([s.split("_", 2)[2] for s in scores.index])
paths = {s: [next(VIDEOS.glob(f"*/120f/{s}/candidate_{k:03d}.mp4")) for k in range(16)] for s in scores.index}

rng, rows = np.random.default_rng(0), np.arange(len(true))
lines = ["Frozen judge on MAGI-1 4.5B, 66 center scenarios, by number of candidates (seeds 0..N-1).",
         "Gain = judge pick minus random pick, 95% CI resampling experiments.", "",
         f"{'N':>3}  {'random':>7}  {'judge':>7}  {'best':>7}  {'gain':>7}  {'95% CI':>18}  {'share of best-possible gain':>28}"]
for n in SUBSETS:
    cache = OUT / f"judge_first{n}.npy"
    if cache.exists():
        judge = np.load(cache)
    else:
        judge = np.array(Parallel(n_jobs=4)(delayed(fj.score)(paths[s][:n]) for s in scores.index))
        np.save(cache, judge)
    t = true[:, :n]
    gain = t[rows, judge.argmax(1)] - t.mean(1)
    best = (t.max(1) - t.mean(1)).mean()
    low, high = interval(gain, experiments, rng)
    lines.append(f"{n:>3}  {t.mean():7.2f}  {t[rows, judge.argmax(1)].mean():7.2f}  {t.max(1).mean():7.2f}  "
                 f"{gain.mean():+7.2f}  [{low:+6.2f}, {high:+6.2f}]  {gain.mean() / best:27.0%}")
text = "\n".join(lines) + "\n"
(P / "outputs/num_candidates/by_candidates.txt").write_text(text)
print(text)
