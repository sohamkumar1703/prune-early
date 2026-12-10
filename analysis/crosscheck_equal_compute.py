"""Run with the local prune-early project root as the argument (NumPy and pandas)."""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

paper = (Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]) / "paper"   # default: this repository
data = paper / "outputs/num_candidates/distill_4.5B_16seeds"
scores = pd.read_csv(data / "per_video_scores.csv", index_col=0)
scores = scores[scores.index.str.contains("perspective-center")].dropna()
truth = scores[[str(i) for i in range(16)]].to_numpy()
grids = np.load(data / "first_second_grids_16seeds.npy", mmap_mode="r")
n = len(truth)
assert grids.shape[:2] == truth.shape == (66, 16)
area = np.zeros((n, 16))
overlap = np.zeros((n, 16, 16))
corr = np.zeros_like(overlap)
for i in range(n):
    moving = grids[i, :, 1:].astype(np.float32)
    masks = moving.max(1) > 0.1
    area[i] = masks.mean((1, 2))
    maps = moving.sum(1).reshape(16, -1)
    maps -= maps.mean(1, keepdims=True)
    for a, b in combinations(range(16), 2):
        union = (masks[a] | masks[b]).sum()
        overlap[i,a,b] = overlap[i,b,a] = (masks[a] & masks[b]).sum() / max(1, union)
        denom = np.sqrt(np.sum(maps[a]**2) * np.sum(maps[b]**2))
        corr[i,a,b] = corr[i,b,a] = (maps[a]*maps[b]).sum()/denom if denom else 0

def normalize(x):
    centered = x - np.median(x, axis=-1, keepdims=True)
    spread = 1.4826*np.median(abs(centered), axis=-1, keepdims=True) + 1e-9
    return np.clip(centered/spread, -30, 30)

def mean_pick(pool, m, report_subset_position=False):
    gains_by_subset = []
    total = np.zeros(n)
    subsets = list(combinations(pool, m))
    for start in range(0, len(subsets), 32):
        ids = np.asarray(subsets[start:start+32])
        idx = (slice(None), ids[:,:,None], ids[:,None,:])
        judge = (normalize(overlap[idx].sum(-1)/(m-1)) + normalize(area[:,ids])
                 + normalize(corr[idx].sum(-1)/(m-1)))
        chosen = np.take_along_axis(ids[None,:,:], judge.argmax(-1)[:,:,None], axis=-1)[:,:,0]
        picked = truth[np.arange(n)[:,None], chosen]
        total += picked.sum(1)
        if report_subset_position:
            gains_by_subset.extend((picked - truth[:,ids].mean(-1)).mean(0))
    if report_subset_position:
        gains = np.asarray(gains_by_subset)
        print("Fixed 0-7 gain and percentile among subsets:", gains[0], 100*(gains <= gains[0]).mean())
    return total/len(subsets)

logs = pd.concat([pd.read_csv(p) for p in sorted((paper/"data/videos/distill_4.5B").glob("gpu*/timing.csv"))])
main = logs[logs.scenario_id.isin(scores.index) & (logs.num_frames==120) & logs.seed.isin(range(8))]
main = main.drop_duplicates(["scenario_id","seed"])
assert len(main)==528
fraction = main.seconds_when_each_chunk_ready.str.split("/").str[0].astype(float).sum()/main.seconds_total.sum()
cost = 1+7*fraction
weight = cost-4
assert 0 < weight < 1
print("Full-video equivalents:",cost,"A100-hours:",cost*main.seconds_total.mean()/3600)
for label,pool in [("fixed 0-7",range(8)),("all eight-seed subsets",range(16))]:
    # Match the original fixed-seed bootstrap and the subset analysis bootstrap.
    seed = 0 if label == "fixed 0-7" else 1
    boot = np.random.default_rng(seed).integers(n, size=(10000, n))
    selected = mean_pick(pool,8,report_subset_position=(len(pool)==16))
    # Each M-subset occurs equally often inside all eight-seed subsets.
    baseline = (1-weight)*mean_pick(pool,4) + weight*mean_pick(pool,5)
    gap = selected-baseline
    print(label, "gain over random:", (selected-truth[:,pool].mean(1)).mean(),
          "matched-compute gain:",gap.mean(), "95% CI:",np.percentile(gap[boot].mean(1),[2.5,97.5]))
