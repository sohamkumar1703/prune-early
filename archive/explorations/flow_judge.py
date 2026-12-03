"""Step 14: the frozen judge's three signals from optical flow instead of the Physics-IQ motion mask.
Rule: outputs/step14/test_rule.txt (written before any flow was computed). No GPU, about 5 minutes.

    python archive/explorations/flow_judge.py

Writes outputs/step14/summary.txt and flow_judge_scores.csv. The frozen judge is not changed.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from prune_early import frozen_judge as fj        # noqa: E402  frozen in step 4: do not edit

MAIN = PROJECT / "outputs/magi_4.5B/distill_4.5B_main"
VIDEOS = PROJECT / "data/videos/distill_4.5B"
OUT = PROJECT / "outputs/step14"
SEEDS, FRAMES, N_BOOT = list(range(8)), 24, 10000
MOVING_ABOVE = 1.0                                 # pixels of flow, fixed in the test rule

true = pd.read_csv(MAIN / "per_video_scores.csv", index_col=0)
true = true[true.index.str.contains("perspective-center")][[str(s) for s in SEEDS]].dropna()
assert true.shape == (66, 8)
scenarios, values = list(true.index), true.to_numpy()
frozen = pd.read_csv(MAIN / "judge_scores.csv", index_col=0).loc[scenarios, [str(s) for s in SEEDS]].to_numpy()


def flow_grid(path):
    """[24, 18, 32]: the fraction of pixels whose flow from the frame before is longer than 1 pixel."""
    video, frames = cv2.VideoCapture(str(path)), []
    while len(frames) < FRAMES:
        ok, frame = video.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    video.release()
    assert len(frames) == FRAMES, path
    grids = [np.zeros((18, 32), np.float32)]
    for before, after in zip(frames, frames[1:]):
        flow = cv2.calcOpticalFlowFarneback(before, after, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        moving = (np.linalg.norm(flow, axis=2) > MOVING_ABOVE).astype(np.float32)
        grids.append(cv2.resize(moving, (32, 18), interpolation=cv2.INTER_AREA))
    return np.stack(grids)


def one_scenario(scenario):
    grids = [flow_grid(next(VIDEOS.glob(f"gpu*/120f/{scenario}/candidate_{seed:03d}.mp4"))) for seed in SEEDS]
    raw = fj.signals_from_grids(grids)
    return fj.score_from_grids(grids), raw


results = Parallel(n_jobs=8)(delayed(one_scenario)(s) for s in scenarios)
flow = np.stack([r[0] for r in results])
pd.DataFrame(flow, index=scenarios, columns=SEEDS).to_csv(OUT / "flow_judge_scores.csv")
rows = np.arange(66)


def interval(gain):
    rng = np.random.default_rng(0)
    boot = [gain[rng.integers(0, 66, 66)].mean() for _ in range(N_BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return f"{gain.mean():+6.2f} [{low:+6.2f}, {high:+6.2f}]"


def gain_of(scores):
    return values[rows, scores.argmax(1)] - values.mean(1)


lines = ["Step 14: the frozen judge's signals from optical flow instead of the Physics-IQ motion mask.",
         "MAGI-1 4.5B, 66 center scenarios x 8 candidates, first second. Gain = pick minus random pick, 95% CI.", "",
         f"random pick {values.mean(1).mean():.2f}, oracle {values.max(1).mean():.2f}", "",
         f"flow judge (main number)            {interval(gain_of(flow))}",
         f"frozen judge, Physics-IQ mask       {interval(gain_of(frozen))}",
         f"flow judge minus frozen judge       {interval(gain_of(flow) - gain_of(frozen))}",
         f"same pick as the frozen judge       {(flow.argmax(1) == frozen.argmax(1)).mean():.0%}  (chance 12.5%)", "",
         "each flow signal alone"]
for name in ("area", "consensus_overlap", "consensus_corr"):
    lines.append(f"  {name:34s}{interval(gain_of(np.stack([r[1][name] for r in results])))}")
text = "\n".join(lines) + "\n"
(OUT / "summary.txt").write_text(text)
print(text)
