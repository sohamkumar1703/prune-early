"""Step 8: can new kinds of first-second signals beat the pixel-motion judge on unseen experiments?
Rule: outputs/step8/test_rule.txt (written before any new signal was computed).

    python archive/explorations/better_judge.py

Same recipe as analysis/held_out_check.py: choose 3 signals on 24B for half the experiments, test on the 4.5B videos
of the other half, 10 halvings both ways. Run once with the old pool and once with old + new, on the same splits.
Writes outputs/step8/summary.txt and splits.csv. The frozen judge is not changed.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "external" / "GeoPhys"), str(PROJECT)]
from prune_early import early_signals as es
from geophys.ensemble import z_mad

OUT = PROJECT / "outputs/step8"
MAIN = PROJECT / "outputs/magi_4.5B/distill_4.5B_main"
VIDEOS_24B = PROJECT / "data/geophys-candidates/videos/candidates"
VIDEOS_45 = PROJECT / "data/videos/distill_4.5B"
PREFIX = PROJECT / "data/inputs/prefix"
THUMB = (128, 72)
SAMPLED = [6, 12, 18, 23]
REPEATS, N_BOOT = 10, 10000


def experiment_of(scenario):
    return scenario.split("_", 2)[2].removesuffix(".mp4")


# ---- the recipe, copied from analysis/held_out_check.py
def agreement(verdict, true, rows):
    r1 = np.argsort(np.argsort(verdict[rows], 1), 1).astype(float)
    r2 = np.argsort(np.argsort(true[rows], 1), 1).astype(float)
    r1 -= r1.mean(1, keepdims=True); r2 -= r2.mean(1, keepdims=True)
    return np.mean((r1 * r2).sum(1) / np.sqrt((r1 ** 2).sum(1) * (r2 ** 2).sum(1)))


def choose(pool, true, tune, how_many=3):
    verdict, used = np.zeros(true.shape), []
    for _ in range(how_many):
        _, name, sign = max((agreement(verdict + s * table, true, tune), n, s)
                            for n, table in pool.items() for s in (1, -1)
                            if n not in [u for u, _ in used])
        verdict = verdict + sign * pool[name]
        used.append((name, sign))
    return used


def gains(choice, pool, true):
    verdict = sum(sign * pool[name] for name, sign in choice)
    return true[np.arange(len(true)), verdict.argmax(1)] - true.mean(1)


# ---- new signals
def last_prefix_frame(scenario):
    video = cv2.VideoCapture(str(PREFIX / f"{scenario}.mp4"))
    frame = None
    while True:
        ok, f = video.read()
        if not ok:
            break
        frame = f
    return cv2.resize(frame, THUMB, interpolation=cv2.INTER_AREA).astype(np.float32)


def video_features(path, prefix_last):
    """Thumbnails at SAMPLED frames, and [jump, change, flicker, sharpness] from the first 24 frames."""
    video, small, sharp = cv2.VideoCapture(str(path)), [], 0.0
    while len(small) < 24:
        ok, frame = video.read()
        if not ok:
            break
        small.append(cv2.resize(frame, THUMB, interpolation=cv2.INTER_AREA).astype(np.float32))
        if len(small) == 24:
            gray = cv2.cvtColor(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    video.release()
    f = np.stack(small)
    jump = np.abs(f[0] - prefix_last).mean()
    change = np.abs(f[23] - f[0]).mean()
    flicker = np.abs(f[2:] - 2 * f[1:-1] + f[:-2]).mean()
    return f[SAMPLED].astype(np.uint8), np.array([jump, change, flicker, sharp])


def extract(paths, scenarios, cache):
    """paths: [scenarios][candidates]. Cached: thumbs [s, c, 4, H, W, 3] and per-video [s, c, 4]."""
    if cache.exists():
        saved = np.load(cache)
        return saved["thumbs"], saved["single"]
    prefix = {s: last_prefix_frame(s) for s in scenarios}
    n, c = len(paths), len(paths[0])
    out = Parallel(n_jobs=8, batch_size=8)(delayed(video_features)(p, prefix[s])
                                           for s, row in zip(scenarios, paths) for p in row)
    thumbs = np.stack([o[0] for o in out]).reshape(n, c, len(SAMPLED), THUMB[1], THUMB[0], 3)
    single = np.stack([o[1] for o in out]).reshape(n, c, 4)
    np.savez_compressed(cache, thumbs=thumbs, single=single)
    return thumbs, single


def centroid_paths(grids):
    """[s, c, 23, 2] centroid (row, col) of moving mass per frame 1-23; empty frames take the grid centre."""
    A = grids[:, :, 1:24].astype(np.float32) / 255
    rows = np.arange(A.shape[-2])[:, None]; cols = np.arange(A.shape[-1])[None, :]
    mass = A.sum((-2, -1))
    r = (A * rows).sum((-2, -1)) / np.maximum(mass, 1e-6)
    c = (A * cols).sum((-2, -1)) / np.maximum(mass, 1e-6)
    empty = mass < 0.5
    r[empty], c[empty] = (A.shape[-2] - 1) / 2, (A.shape[-1] - 1) / 2
    return np.stack([r, c], -1)


def new_signals(thumbs, single, grids):
    t = thumbs.astype(np.float32)
    median = np.median(t, axis=1, keepdims=True)                      # per-pixel median over candidates
    distance = np.abs(t - median).mean((-3, -2, -1))                  # [s, c, 4]
    path = centroid_paths(grids)
    raw = {
        "appearance_consensus_end": -distance[:, :, -1],
        "appearance_consensus_mean": -distance.mean(2),
        "jump": single[:, :, 0],
        "change": single[:, :, 1],
        "flicker": single[:, :, 2],
        "sharpness": single[:, :, 3],
        "path_consensus": -np.linalg.norm(path - np.median(path, axis=1, keepdims=True), axis=-1).mean(-1),
        "path_speed": np.linalg.norm(np.diff(path, axis=2), axis=-1).mean(-1),
    }
    return {k: np.nan_to_num(z_mad(v)) for k, v in raw.items()}


def old_signals(grids, past):
    return {k.removeprefix("pixel motion "): v for k, v in es.pixel_motion_signals(grids, past, 1.0).items()}


def interval(values, groups):
    rng = np.random.default_rng(0)
    members = [np.where(groups == g)[0] for g in np.unique(groups)]
    boot = [np.concatenate([values[members[j]] for j in rng.integers(0, len(members), len(members))]).mean()
            for _ in range(N_BOOT)]
    return np.percentile(boot, [2.5, 97.5])


OUT.mkdir(parents=True, exist_ok=True)

# 24B: tuning data
table_24b = pd.read_csv(PROJECT / "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv")
scenarios_24b = list(table_24b["scenario_id"])
true_24b = table_24b.iloc[:, 1:17].to_numpy()
saved = np.load(PROJECT / "outputs/signals_24B/motion_grids.npz")
grids_24b, past_24b = saved["attempts"], saved["past"]
exp_24b = np.array([experiment_of(s) for s in scenarios_24b])
thumbs, single = extract([[VIDEOS_24B / s / f"candidate_{c:03d}.mp4" for c in range(16)] for s in scenarios_24b],
                         scenarios_24b, OUT / "features_24b.npz")
old_24b = old_signals(grids_24b, past_24b)
both_24b = {**old_24b, **new_signals(thumbs, single, grids_24b)}

# 4.5B: the 66 center scenarios x 8 seeds
scores = pd.read_csv(MAIN / "per_video_scores.csv", index_col=0)
scores = scores[scores.index.str.contains("perspective-center")].dropna()
true_45 = scores.to_numpy()
scenarios_45 = list(scores.index)
exp_45 = np.array([experiment_of(s) for s in scenarios_45])
grids_45 = np.load(MAIN / "motion_grids_5s.npz")["attempts"][:, :, :24]
number_24b = {s[:4]: i for i, s in enumerate(scenarios_24b)}
past_45 = past_24b[[number_24b[s[:4]] for s in scenarios_45]]
paths_45 = [[next(VIDEOS_45.glob(f"gpu*/120f/{s}/candidate_{c:03d}.mp4")) for c in range(8)] for s in scenarios_45]
thumbs, single = extract(paths_45, scenarios_45, OUT / "features_45.npz")
old_45 = old_signals(grids_45, past_45)
both_45 = {**old_45, **new_signals(thumbs, single, grids_45)}

frozen = gains([("consensus_overlap", 1), ("area", 1), ("consensus_corr", 1)], old_45, true_45)
print(f"frozen judge, this code: {frozen.mean():+.2f} (expected +4.46)")

# held-out, same splits for both pools
results, rows = {"old": [], "old + new": []}, []
for repeat in range(REPEATS):
    names = np.array(sorted(set(exp_45)))
    half = set(np.random.default_rng(repeat).choice(names, 33, replace=False))
    per = {k: np.zeros(66) for k in results}
    for tuned_on in (True, False):
        tune = np.where([(e in half) == tuned_on for e in exp_24b])[0]
        test = np.array([(e in half) != tuned_on for e in exp_45])
        for label, pool_24b, pool_45 in (("old", old_24b, old_45), ("old + new", both_24b, both_45)):
            choice = choose(pool_24b, true_24b, tune)
            per[label][test] = gains(choice, {k: v[test] for k, v in pool_45.items()}, true_45[test])
            rows.append({"repeat": repeat, "tuned_on_half_a": tuned_on, "pool": label, "signals": str(choice),
                         "gain": per[label][test].mean()})
    for k in results:
        results[k].append(per[k])
    print(f"repeat {repeat}: old {per['old'].mean():+.2f}, old + new {per['old + new'].mean():+.2f}", flush=True)

old_mean, new_mean = np.mean(results["old"], 0), np.mean(results["old + new"], 0)
difference = new_mean - old_mean
lines = [f"frozen judge (reference)        {frozen.mean():+.2f}"]
for label, values in (("held out, old pool", old_mean), ("held out, old + new pool", new_mean),
                      ("difference (main number)", difference)):
    low, high = interval(values, exp_45)
    lines.append(f"{label:31s} {values.mean():+.2f}   95% CI [{low:+.2f}, {high:+.2f}]")
splits = pd.DataFrame(rows)
splits.to_csv(OUT / "splits.csv", index=False)
new_splits = splits[splits.pool == "old + new"]
lines.append(f"halves where old + new beat old  {(new_splits.gain.to_numpy() > splits[splits.pool == 'old'].gain.to_numpy()).sum()} of {len(new_splits)}")
lines.append("signal use, old + new pool:\n" + pd.Series([n for c in new_splits.signals for n, _ in eval(c)]).value_counts().to_string())

full = choose(both_24b, true_24b, np.arange(198))
lines.append(f"\nchosen on all 198 24B scenarios, old + new: {full}")
lines.append(f"  that choice on 4.5B (in-sample for these experiments): {gains(full, both_45, true_45).mean():+.2f}")

# Kandinsky-WM transfer: the full-data choice, applied unchanged
lb = pd.read_csv(PROJECT / "outputs/public_sets/per_video_scores.csv")
kand = lb[lb.set == "kandinsky"]
scen_k = sorted(kand.scenario_id.unique())
true_k = kand.pivot(index="scenario_id", columns="run", values="score").loc[scen_k].to_numpy()
paths_k = kand.pivot(index="scenario_id", columns="run", values="path").loc[scen_k].to_numpy()
grids_k = np.load(PROJECT / "outputs/public_sets/grids_kandinsky.npz")["attempts"][:, :, :24]
past_k = past_24b[[number_24b[s[:4]] for s in scen_k]]
thumbs, single = extract([list(r) for r in paths_k], scen_k, OUT / "features_kandinsky.npz")
both_k = {**old_signals(grids_k, past_k), **new_signals(thumbs, single, grids_k)}
exp_k = np.array([experiment_of(s) for s in scen_k])
for label, choice in (("frozen", [("consensus_overlap", 1), ("area", 1), ("consensus_corr", 1)]), ("old + new full choice", full)):
    g = gains(choice, both_k, true_k)
    low, high = interval(g, exp_k)
    lines.append(f"Kandinsky-WM, {label:22s} {g.mean():+.2f}   95% CI [{low:+.2f}, {high:+.2f}]")

text = "\n".join(lines) + "\n"
(OUT / "summary.txt").write_text(text)
print(text)
