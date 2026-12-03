"""The V-JEPA 2 surprise baseline (Table 1). A video world model's prediction error used as a physics score,
lower surprise is taken as better. Uses surprise.py (next to this script) with the settings used on MAGI-1 24B, not tuned.

    python analysis/vjepa_surprise.py            # about 1 minute per scenario on one GPU
    python analysis/vjepa_surprise.py --more     # seeds 8-15, cache only

Writes outputs/magi_4.5B/distill_4.5B_main/vjepa_surprise.txt and a cache next to it.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
import surprise as su                         # noqa: E402  surprise.py, next to this script

MAIN = PROJECT / "outputs/magi_4.5B/distill_4.5B_main"
VIDEOS = PROJECT / "data/videos/distill_4.5B"
PAST = PROJECT / "data/physics-IQ-benchmark-verified/split-videos/conditioning/30FPS"
CACHE = MAIN / "vjepa_surprise"
SEEDS = list(range(8))
N_BOOT = 10000
MORE = "--more" in sys.argv
if MORE:                                      # seeds 8-15: only fill the cache, for the seed check
    VIDEOS, CACHE, SEEDS = PROJECT / "data/videos/distill_4.5B_more", PROJECT / "outputs/num_candidates/vjepa_more", list(range(8, 16))

scores = pd.read_csv(MAIN / "per_video_scores.csv", index_col=0)
scores = scores[scores.index.str.contains("perspective-center")][[str(s) for s in range(8)]].dropna()
assert scores.shape == (66, 8)
scenarios, true = list(scores.index), scores.to_numpy()

CACHE.mkdir(exist_ok=True)
device = "mps" if torch.backends.mps.is_available() else "cpu"
model, start, done = None, time.time(), 0
curves = []
for i, scenario in enumerate(scenarios):
    cached = CACHE / f"{scenario}.npz"
    if not cached.exists():
        if model is None:
            model = su.load_model(device)
        past_path = next(PAST.glob(f"{scenario[:4]}_conditioning-videos_30FPS_*take-1*.mp4"))
        past = su.read_frames(past_path, source_fps=30, count=su.PAST_FRAMES, from_end=True)
        means, tops = [], []
        for seed in SEEDS:
            video = next(VIDEOS.glob(f"gpu*/120f/{scenario}/candidate_{seed:03d}.mp4"))
            generated = su.read_frames(video, source_fps=24, count=su.GENERATED_FRAMES)
            mean, top = su.surprise_curve(model, past, generated, device)
            means.append(mean); tops.append(top)
        np.savez(cached, mean=np.stack(means), top=np.stack(tops))
        done += 1
        print(f"  {i + 1}/66 {scenario[:40]:40s} {(time.time() - start) / done:.0f} s each", flush=True)
    curves.append(np.load(cached)["mean"])                    # [8 candidates, 10 half-second blocks]
curves = np.stack(curves)                                     # [66, 8, 10]
if MORE:
    sys.exit("cache filled: " + str(CACHE))


def gain(seconds):
    surprise = curves[:, :, :int(round(seconds / su.BLOCK_SECONDS))].mean(2)
    pick = true[np.arange(66), surprise.argmin(1)]
    values = pick - true.mean(1)
    rng = np.random.default_rng(0)
    boot = [values[rng.integers(0, 66, 66)].mean() for _ in range(N_BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return f"pick {pick.mean():6.2f}   gain {values.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


lines = ["V-JEPA 2 surprise (mean prediction error, lowest is picked) on MAGI-1 4.5B, 66 center scenarios x 8 candidates.",
         "Same code and settings as on 24B, not tuned. Gain = pick minus random pick, 95% CI.", "",
         f"random pick           {true.mean(1).mean():6.2f}",
         f"surprise, first 1 s   {gain(1.0)}",
         f"surprise, whole 5 s   {gain(5.0)}",
         f"oracle                {true.max(1).mean():6.2f}"]
text = "\n".join(lines) + "\n"
(MAIN / "vjepa_surprise.txt").write_text(text)
print(text)
