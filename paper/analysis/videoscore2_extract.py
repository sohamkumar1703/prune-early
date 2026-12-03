"""VideoScore2 baseline, part 1. Cut the first second of every candidate into small frame files for VideoScore2.

Each video is decoded once (no re-encoding). Frames 0, 3, 7, 10, 13, 16, 20 and 23 are kept, resized to 448 x 252.

    python analysis/videoscore2_extract.py

Writes outputs/videoscore2/clips/<set>.npz and <set>.csv. Then run paper/generation/run_videoscore2.sh on a GPU.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

P = Path(__file__).resolve().parent.parent
OUT = P / "outputs/videoscore2/clips"
KEEP = [0, 3, 7, 10, 13, 16, 20, 23]
WIDTH, HEIGHT = 448, 252


def first_second(path):
    capture = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < 24:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"{path}: only {len(frames)} frames")
        frames.append(frame)
    return np.stack([cv2.cvtColor(cv2.resize(frames[i], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA),
                                  cv2.COLOR_BGR2RGB) for i in KEEP])


prompts = pd.read_csv(P / "data/inputs/prompts.csv").set_index("scenario_id")["prompt"]
center = pd.read_csv(P / "outputs/magi_4.5B/distill_4.5B_main/per_video_scores.csv", index_col=0)
center = list(center[center.index.str.contains("perspective-center")].dropna().index)
assert len(center) == 66

sets = {"magi45": [(s, seed, next((P / "data/videos/distill_4.5B").glob(f"gpu*/120f/{s}/candidate_{seed:03d}.mp4")))
                   for s in center for seed in range(8)]}
# MAGI-1 24B (added 2026-11-04): the frozen judge was chosen on these, so only test A is a fair test here
order_24b = pd.read_csv(P.parent / "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv")["scenario_id"]
sets["magi24b"] = [(s, k, P / f"data/geophys-candidates/videos/candidates/{s}/candidate_{k:03d}.mp4")
                   for s in order_24b for k in range(16)]

OUT.mkdir(parents=True, exist_ok=True)
for name, rows in sets.items():
    if (OUT / f"{name}.npz").exists():
        print(name, "done already"); continue
    frames = Parallel(n_jobs=8, batch_size=8)(delayed(first_second)(path) for _, _, path in rows)
    pd.DataFrame({"scenario_id": [s for s, _, _ in rows], "run": [r for _, r, _ in rows],
                  "prompt": [prompts[s] for s, _, _ in rows]}).to_csv(OUT / f"{name}.csv", index=False)
    np.savez_compressed(OUT / f"{name}.npz", frames=np.stack(frames))
    print(name, len(rows), "clips", flush=True)
