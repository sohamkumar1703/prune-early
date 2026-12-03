"""Table 1, single signals. Each of the judge's three signals used alone, on the 528 main-run videos.
Chosen after the main test, so this is an ablation of the judge, not a separate test.

    python analysis/simple_baselines.py

Writes outputs/magi_4.5B/distill_4.5B_main/simple_baselines.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT.parent / "external" / "GeoPhys"), str(PROJECT)]
from prune_early import early_signals as es        # noqa: E402

MAIN = PROJECT / "outputs/magi_4.5B/distill_4.5B_main"
N_BOOT = 10000

scores = pd.read_csv(MAIN / "per_video_scores.csv", index_col=0)
scores = scores[scores.index.str.contains("perspective-center")].dropna()
assert scores.shape == (66, 8)
scenarios, true = list(scores.index), scores.to_numpy()
attempts = np.load(MAIN / "motion_grids_5s.npz")["attempts"]
saved = np.load(PROJECT / "outputs/signals_24B/motion_grids.npz")
table = pd.read_csv(PROJECT.parent / "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv")
number = {s[:4]: i for i, s in enumerate(table["scenario_id"])}
past = saved["past"][[number[s[:4]] for s in scenarios]]
pool = {k.removeprefix("pixel motion "): v for k, v in es.pixel_motion_signals(attempts, past, 1.0).items()}


def gain(verdict):
    values = true[np.arange(66), verdict.argmax(1)] - true.mean(1)
    rng = np.random.default_rng(0)            # one center scenario per experiment, so this resamples experiments
    boot = [values[rng.integers(0, 66, 66)].mean() for _ in range(N_BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return f"{values.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


lines = ["Simple baselines on MAGI-1 4.5B, 66 center scenarios x 8, first second. Gain = pick minus random, 95% CI.",
         "Post hoc: chosen after the main test, as an ablation of the frozen judge.", ""]
frozen = pool["consensus_overlap"] + pool["area"] + pool["consensus_corr"]
lines.append(f"frozen judge (3 signals)        {gain(frozen)}   (must be +4.46)")
for name, label in [("area", "most motion (area alone)"), ("consensus_overlap", "consensus overlap alone"),
                    ("consensus_corr", "consensus correlation alone")]:
    lines.append(f"{label:31} {gain(pool[name])}")
lines.append(f"{'least motion (-area)':31} {gain(-pool['area'])}")
text = "\n".join(lines) + "\n"
(MAIN / "simple_baselines.txt").write_text(text)
print(text)
