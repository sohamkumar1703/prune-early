"""How much could any early judge gain? A "peek" judge that cheats by looking at the real video.

    python archive/explorations/peek_ceiling.py

For each candidate it measures how well the candidate's motion over the first T seconds matches the real video's
(moving-area IoU, and motion-map correlation), and picks the best match. No real judge can see the real future, so
the gain of this pick is a rough ceiling for judging "is this start right?" after T seconds. Compared with the
frozen judge on MAGI-1 4.5B, Cosmos3 Super and Nano (step 4b) and the two leaderboard sets (step 6).
Writes outputs/public_sets/peek_ceiling.csv and peek_ceiling.txt.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

P = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(P / "external" / "GeoPhys"), str(P)]
from prune_early import early_signals as es

REAL = P / "data/physics-IQ-benchmark-verified/split-videos/testing/24FPS"
MAIN, STEP4B, STEP6 = P / "outputs/magi_4.5B/distill_4.5B_main", P / "outputs/public_candidates", P / "outputs/public_sets"
FROZEN = ["consensus_overlap", "area", "consensus_corr"]
N_BOOT = 5000


def grid(path):
    return (255 * es.motion_grid(path, 120)[:120]).astype(np.uint8)


def real_grids(scenarios, cache):
    if cache.exists():
        return np.load(cache)["real"]
    paths = [next(REAL.glob(f"{s[:4]}_*take-1*.mp4")) for s in scenarios]
    real = np.stack(Parallel(n_jobs=4)(delayed(grid)(p) for p in paths))
    np.savez_compressed(cache, real=real)
    return real


def match(attempts, real, seconds):
    """[scenarios, candidates] moving-area IoU and motion-map correlation with the real video over the first T s."""
    a = attempts[:, :, 1:24 * seconds].astype(np.float32) / 255
    r = real[:, None, 1:24 * seconds].astype(np.float32) / 255
    area_a, area_r = a.max(2) > 0.1, r.max(2) > 0.1
    iou = (area_a & area_r).sum((2, 3)) / np.maximum((area_a | area_r).sum((2, 3)), 1)
    map_a, map_r = a.sum(2), r.sum(2)
    corr = np.array([[es._corr(map_a[i, k], map_r[i, 0]) for k in range(a.shape[1])] for i in range(len(a))])
    return iou, np.nan_to_num(corr)


def gain(score, true, experiment):
    """Mean (pick - random) and a 95% interval resampling experiments."""
    g = true[np.arange(len(true)), score.argmax(1)] - true.mean(1)
    groups = [np.where(experiment == e)[0] for e in np.unique(experiment)]
    rng = np.random.default_rng(0)
    boot = [np.concatenate([g[groups[j]] for j in rng.integers(0, len(groups), len(groups))]).mean()
            for _ in range(N_BOOT)]
    return g.mean(), *np.percentile(boot, [2.5, 97.5])


def rows_for(name, attempts, true, real, past, scenarios):
    experiment = np.array([s.split("_", 2)[2] for s in scenarios])
    pool = es.pixel_motion_signals(attempts, past, 1.0) if past is not None else None
    out = []
    if pool is not None:
        judge = sum(pool[f"pixel motion {n}"] for n in FROZEN)
        out.append(dict(model=name, judge="frozen judge", seconds=1, **dict(zip(["gain", "low", "high"], gain(judge, true, experiment)))))
    for seconds in range(1, 6):
        iou, corr = match(attempts, real, seconds)
        for label, score in (("peek: area IoU", iou), ("peek: motion corr", corr)):
            out.append(dict(model=name, judge=label, seconds=seconds,
                            **dict(zip(["gain", "low", "high"], gain(score, true, experiment)))))
    out.append(dict(model=name, judge="best possible", seconds=5, gain=(true.max(1) - true.mean(1)).mean(), low=np.nan, high=np.nan))
    return out


rows = []
# MAGI-1 4.5B: 66 center scenarios x 8 seeds, and as two groups of 4 seeds to compare with the 4-run models
center = pd.read_csv(MAIN / "per_video_scores.csv", index_col=0)
center = center[center.index.str.contains("perspective-center")].dropna()
scenarios = list(center.index)
magi = np.load(MAIN / "motion_grids_5s.npz")["attempts"]
real_center = real_grids(scenarios, STEP6 / "real_grids_center.npz")
table = pd.read_csv(P / "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv")
number = {s[:4]: i for i, s in enumerate(table["scenario_id"])}
past = np.load(P / "outputs/signals_24B/motion_grids.npz")["past"][[number[s[:4]] for s in scenarios]]
true = center.to_numpy()
rows += rows_for("MAGI-1 4.5B, 8 seeds", magi, true, real_center, past, scenarios)
for seeds in ([0, 1, 2, 3], [4, 5, 6, 7]):
    rows += rows_for(f"MAGI-1 4.5B, seeds {seeds[0]}-{seeds[-1]}", magi[:, seeds], true[:, seeds], real_center, past, scenarios)

# Cosmos3 Super and Nano (step 4b): same 66 center scenarios, 4 runs
per_video = pd.read_csv(STEP4B / "per_video_scores.csv")
for model in ("super", "nano"):
    order = (STEP4B / f"judge_scenarios_{model}.txt").read_text().split("\n")
    attempts = np.load(STEP4B / f"motion_grids_5s_{model}.npz")["attempts"][[order.index(s) for s in scenarios]]
    t = per_video[per_video.model == model].pivot(index="scenario_id", columns="run", values="score").loc[scenarios].to_numpy()
    rows += rows_for(f"Cosmos3-{model.capitalize()}", attempts, t, real_center, past, scenarios)

# Leaderboard sets (step 6): all 198 scenarios, 4 runs; the frozen judge numbers are in outputs/public_sets/summary.txt
lb = pd.read_csv(STEP6 / "per_video_scores.csv")
all_scenarios = sorted(lb.scenario_id.unique())
real_all = real_grids(all_scenarios, STEP6 / "real_grids_all.npz")
for name, part in lb.groupby("set"):
    paths = part.pivot(index="scenario_id", columns="run", values="path").loc[all_scenarios].to_numpy()
    cache = STEP6 / f"grids_{name}.npz"
    if cache.exists():
        attempts = np.load(cache)["attempts"]
    else:
        attempts = np.stack(Parallel(n_jobs=4)(delayed(grid)(p) for p in paths.ravel())).reshape(*paths.shape, 120, *real_all.shape[2:])
        np.savez_compressed(cache, attempts=attempts)
    t = part.pivot(index="scenario_id", columns="run", values="score").loc[all_scenarios].to_numpy()
    rows += rows_for(name, attempts, t, real_all, None, all_scenarios)

result = pd.DataFrame(rows).round(2)
result.to_csv(STEP6 / "peek_ceiling.csv", index=False)
wide = result.pivot_table(index=["model", "judge"], columns="seconds", values="gain", sort=False)
text = wide.to_string() + "\n"
(STEP6 / "peek_ceiling.txt").write_text(text)
print(text)
