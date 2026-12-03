"""Further checks on the 528 main-run videos: gain by physics category, by number of candidates, by how many
seconds the judge sees, and re-tuning on random splits. The frozen judge is not changed.

    python analysis/extra_experiments.py

Writes by_category.csv, by_candidates.csv, by_time.csv, retune_splits.csv and extra_summary.txt to
outputs/magi_4.5B/distill_4.5B_main. The first run reads 5 s of motion from every video and caches it.
"""
import csv
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT.parent / "external" / "GeoPhys"), str(PROJECT)]
from prune_early import early_signals as es
from geophys.ensemble import z_mad

MAIN = PROJECT / "outputs/magi_4.5B/distill_4.5B_main"
VIDEOS = PROJECT / "data/videos/distill_4.5B"
FROZEN = ["consensus_overlap", "area", "consensus_corr"]
SPLITS, N_BOOT = 10, 10000


def interval(values):
    rng = np.random.default_rng(0)
    boot = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(N_BOOT)]
    return np.percentile(boot, [2.5, 97.5])


def row(name, values, **extra):
    low, high = interval(values)
    return {"name": name, **extra, "gain": values.mean(), "low": low, "high": high}


scores = pd.read_csv(MAIN / "per_video_scores.csv", index_col=0)
scores = scores[scores.index.str.contains("perspective-center")].dropna()
assert scores.shape == (66, 8)
scenarios = list(scores.index)
true = scores.to_numpy()
rows = np.arange(66)

cache = MAIN / "motion_grids_5s.npz"
if cache.exists():
    attempts = np.load(cache)["attempts"]
else:
    paths = [next(VIDEOS.glob(f"gpu*/120f/{s}/candidate_{k:03d}.mp4")) for s in scenarios for k in range(8)]
    grids = Parallel(n_jobs=4, batch_size=8)(delayed(es.motion_grid)(p, 120) for p in paths)
    attempts = (np.stack(grids).reshape(66, 8, 120, es.GRID_H, es.GRID_W) * 255).round().astype(np.uint8)
    np.savez_compressed(cache, attempts=attempts)

saved = np.load(PROJECT / "outputs/signals_24B/motion_grids.npz")
table = pd.read_csv(PROJECT.parent / "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv")
number = {s[:4]: i for i, s in enumerate(table["scenario_id"])}
past = saved["past"][[number[s[:4]] for s in scenarios]]


def pool_at(seconds):
    return {k.removeprefix("pixel motion "): v for k, v in es.pixel_motion_signals(attempts, past, seconds).items()}


def pick(choice, pool, wanted=rows):
    verdict = sum(sign * pool[name][wanted] for name, sign in choice)
    return true[wanted, verdict.argmax(1)]


frozen_choice = [(n, 1) for n in FROZEN]
pool = pool_at(1.0)
frozen_pick = pick(frozen_choice, pool)
frozen_gain = frozen_pick - true.mean(1)
lines = [f"frozen check: {frozen_gain.mean():+.2f} (summary.txt says +4.46)"]
assert abs(frozen_gain.mean() - 4.46) < 0.01

# 1. Physics category
labels = pd.read_csv(PROJECT.parent / "external/physics-IQ-benchmark/descriptions/descriptions_original.csv")
category = {s[:4]: c for s, c in zip(labels["scenario"], labels["category"])}
groups = np.array([category[s[:4]] for s in scenarios])
by_category = pd.DataFrame([row(c, frozen_gain[groups == c], experiments=int((groups == c).sum()),
                                random=true[groups == c].mean(), pick=frozen_pick[groups == c].mean())
                            for c in sorted(set(groups))])
by_category.to_csv(MAIN / "by_category.csv", index=False)

# 2. Number of candidates: every subset, signals rebuilt inside the subset as the judge would
A = attempts[:, :, 1:24].astype(np.float32) / 255
maps, areas = A.sum(2), A.max(2) > 0.1
overlap, corr = np.zeros((66, 8, 8)), np.zeros((66, 8, 8))
for i in rows:
    for a, b in combinations(range(8), 2):
        union = (areas[i, a] | areas[i, b]).sum()
        overlap[i, a, b] = overlap[i, b, a] = (areas[i, a] & areas[i, b]).sum() / max(union, 1)
        corr[i, a, b] = corr[i, b, a] = es._corr(maps[i, a], maps[i, b])
area = areas.mean((2, 3))


def subset_gain(keep):
    keep = np.array(keep)
    others = np.array([[o for o in keep if o != k] for k in keep])
    table_overlap = np.stack([[overlap[i, k, others[j]].mean() for j, k in enumerate(keep)] for i in rows])
    table_corr = np.stack([[corr[i, k, others[j]].mean() for j, k in enumerate(keep)] for i in rows])
    verdict = sum(np.nan_to_num(z_mad(t)) for t in (table_overlap, area[:, keep], table_corr))
    choice = keep[verdict.argmax(1)]
    return true[rows, choice] - true[:, keep].mean(1)


by_candidates = []
for m in (2, 3, 4, 6, 8):
    gains = np.mean([subset_gain(s) for s in combinations(range(8), m)], axis=0)
    oracle = np.mean([(true[:, list(s)].max(1) - true[:, list(s)].mean(1)).mean() for s in combinations(range(8), m)])
    by_candidates.append(row(f"{m} candidates", gains, candidates=m, oracle_gain=oracle))
by_candidates = pd.DataFrame(by_candidates)
by_candidates.to_csv(MAIN / "by_candidates.csv", index=False)
assert abs(by_candidates.gain.iloc[-1] - frozen_gain.mean()) < 0.01

# 3. The same frozen recipe, shown more of each video
ready = []
for path in VIDEOS.glob("gpu*/timing.csv"):
    for r in csv.DictReader(open(path)):
        if r["num_frames"] == "120" and "center" in r["scenario_id"]:
            ready.append([float(x) for x in r["seconds_when_each_chunk_ready"].split("/")])
ready = np.array(ready).mean(0) / 60
by_time = pd.DataFrame([row(f"{t} s", pick(frozen_choice, pool_at(float(t))) - true.mean(1), seconds=t,
                            minutes_ready=ready[t - 1], share_of_run=ready[t - 1] / ready[-1])
                        for t in range(1, 6)])
by_time.to_csv(MAIN / "by_time.csv", index=False)


# 4. Retune on 4.5B: choose on half of the experiments, test on the other half, both ways
def agreement(verdict, wanted):
    r1 = np.argsort(np.argsort(verdict[wanted], 1), 1).astype(float)
    r2 = np.argsort(np.argsort(true[wanted], 1), 1).astype(float)
    r1 -= r1.mean(1, keepdims=True); r2 -= r2.mean(1, keepdims=True)
    return np.nanmean((r1 * r2).sum(1) / np.sqrt((r1 ** 2).sum(1) * (r2 ** 2).sum(1) + 1e-12))


def choose(wanted, how_many):
    verdict, used = np.zeros(true.shape), []
    for _ in range(how_many):
        _, name, sign = max((agreement(verdict + s * t, wanted), n, s) for n, t in pool.items() for s in (1, -1)
                            if n not in [u for u, _ in used])
        verdict = verdict + sign * pool[name]
        used.append((name, sign))
    return used


retuned, splits = {1: [], 3: []}, []
for split in range(SPLITS):
    half = np.random.default_rng(split).permutation(66)[:33]
    other = np.setdiff1d(rows, half)
    gain = {1: np.zeros(66), 3: np.zeros(66)}
    for tune, test in ((half, other), (other, half)):
        for how_many in (1, 3):
            choice = choose(tune, how_many)
            gain[how_many][test] = pick(choice, pool, test) - true[test].mean(1)
            splits.append({"split": split, "signals": how_many, "chosen": str(choice), "gain": gain[how_many][test].mean(),
                           "frozen_same_half": frozen_gain[test].mean()})
    for how_many in (1, 3):
        retuned[how_many].append(gain[how_many])
splits = pd.DataFrame(splits)
splits.to_csv(MAIN / "retune_splits.csv", index=False)

lines += ["", "BY CATEGORY", by_category.round(2).to_string(index=False),
          "", "BY NUMBER OF CANDIDATES", by_candidates.round(2).to_string(index=False),
          "", "BY TIME, same recipe", by_time.round(2).to_string(index=False), "", "RETUNED ON 4.5B, held out"]
for how_many in (1, 3):
    gain = np.mean(retuned[how_many], axis=0)
    difference = gain - frozen_gain
    low, high = interval(gain)
    d_low, d_high = interval(difference)
    wins = (splits[splits.signals == how_many].gain > splits[splits.signals == how_many].frozen_same_half).sum()
    lines.append(f"{how_many} signals: gain {gain.mean():+.2f} [{low:+.2f}, {high:+.2f}], minus frozen {difference.mean():+.2f} "
                 f"[{d_low:+.2f}, {d_high:+.2f}], beats frozen in {wins} of {2 * SPLITS} halves")
lines.append(pd.Series([n for c in splits[splits.signals == 3].chosen for n in eval(c)]).value_counts().to_string())
text = "\n".join(lines) + "\n"
(MAIN / "extra_summary.txt").write_text(text)
print(text)
