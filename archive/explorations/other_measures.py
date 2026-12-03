"""Is the judge's pick also better by measures that do not use the Physics-IQ motion mask? No GPU, no new runs.

    python archive/explorations/other_measures.py

For the 66 center scenarios x seeds 0-7 of MAGI-1 4.5B, the frozen judge's pick (first second) against a random
pick, on each measure of the finished 5 s video:
  the four parts of the Physics-IQ score (three compare motion masks, the fourth is pixel error against the real video)
  GeoPhys++ score and V-JEPA 2 surprise, which read embeddings and never see the real continuation
Each is turned so that higher is better. 95% CI resampling experiments.
Writes outputs/magi_4.5B/distill_4.5B_main/other_measures.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "external" / "physics-IQ-benchmark"))
from physiq.calculate_iq_score_stable import IQTable, VIEWS, clip      # noqa: E402  official

MAIN = PROJECT / "outputs/magi_4.5B/distill_4.5B_main"
SEEDS, N_BOOT = list(range(8)), 10000

true = pd.read_csv(MAIN / "per_video_scores.csv", index_col=0)
true = true[true.index.str.contains("perspective-center")][[str(s) for s in SEEDS]].dropna()
scenarios = list(true.index)
judge = pd.read_csv(MAIN / "judge_scores.csv", index_col=0).loc[scenarios, [str(s) for s in SEEDS]].to_numpy()
pick = judge.argmax(1)
assert true.shape == (66, 8)

parts = {}                                             # name -> [66, 8], 0-100, higher is better
for seed in SEEDS:
    table = IQTable.from_csv(str(MAIN / f"metrics_seed{seed:03d}.csv"))
    by_view = clip(table.compute_scores_scenario_by_view())
    experiments = list(table.df["scenario"].str.removesuffix(".mp4"))
    center = [experiments.index(s.split("_", 2)[2]) * len(VIEWS) + VIEWS.index("perspective-center") for s in scenarios]
    for column in by_view.columns:
        parts.setdefault(column, np.zeros((66, 8)))[:, seed] = 100 * by_view[column].to_numpy()[center]
assert np.allclose(parts["final_arithmetic"], true.to_numpy(), atol=1e-6)      # same numbers as the main test

geophys = pd.read_csv(MAIN / "geophys_scores.csv", index_col=0).loc[scenarios].to_numpy()
surprise = np.stack([np.load(MAIN / "vjepa_surprise" / f"{s}.npz")["mean"].mean(1) for s in scenarios])


def ranks(values):                                     # 0 = worst, 1 = best of the 8, higher value is better
    return values.argsort(1).argsort(1) / 7


def row(name, values):
    gain = values[np.arange(66), pick] - values.mean(1)
    rng = np.random.default_rng(0)
    boot = [gain[rng.integers(0, 66, 66)].mean() for _ in range(N_BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return f"{name:44s} {values.mean(1).mean():8.2f} {values[np.arange(66), pick].mean():8.2f}   {gain.mean():+6.2f} [{low:+6.2f}, {high:+6.2f}]"


head = f"{'measure':44s} {'random':>8s} {'pick':>8s}   gain, 95% CI"
lines = ["The frozen judge's pick (first second) against a random pick, MAGI-1 4.5B, 66 center scenarios x 8 candidates.",
         "Each measure is of the finished 5 s video, higher is better.", "",
         "Parts of the Physics-IQ score (0-100, the score is their mean)", head,
         row("score (all four)", parts["final_arithmetic"]),
         row("spatial IoU (motion masks)", parts["spatial_iou_v1_score"]),
         row("spatiotemporal IoU (motion masks)", parts["spatiotemporal_iou_v1_score"]),
         row("weighted spatial IoU (motion masks)", parts["weighted_spatial_iou_v1_score"]),
         row("pixel error vs the real video (no masks)", parts["v1_mse_score"]),
         row("the three mask parts, mean", (parts["spatial_iou_v1_score"] + parts["spatiotemporal_iou_v1_score"] + parts["weighted_spatial_iou_v1_score"]) / 3),
         "", "Measures that never see the real video (rank among the 8 candidates, 0 = worst, 1 = best, random = 0.5)", head,
         row("GeoPhys++ on the full video", ranks(-geophys)),
         row("V-JEPA 2 surprise on the full video", ranks(-surprise))]
text = "\n".join(lines) + "\n"
(MAIN / "other_measures.txt").write_text(text)
print(text)
