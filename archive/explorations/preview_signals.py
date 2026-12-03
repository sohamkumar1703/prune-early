"""Step 13: each of the frozen judge's three signals alone, on MAGI-1's early previews of the first
second. Same candidates and scoring as analysis/preview_results.py (66 center scenarios x seeds 0-3). No GPU; the frozen
judge is unchanged. Post hoc, like analysis/simple_baselines.py: an ablation, not part of the step 13 test rule.

    python analysis/preview_signals.py

Writes outputs/early_guesses/preview_signals.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT / "external" / "GeoPhys"), str(PROJECT)]
from prune_early import frozen_judge as fj        # noqa: E402  frozen in step 4: do not edit

PREVIEWS = PROJECT / "data/early_guesses/preview_4.5B"
MAIN_VIDEOS = PROJECT / "data/videos/distill_4.5B"
SEEDS = [0, 1, 2, 3]
LEVELS = ["0.02", "0.10", "0.30", "1.00"]
N_BOOT = 10000

true = pd.read_csv(PROJECT / "outputs/magi_4.5B/distill_4.5B_main/per_video_scores.csv", index_col=0)
true = true[true.index.str.contains("perspective-center")][[str(s) for s in SEEDS]]
assert true.shape == (66, 4) and true.notna().all().all()
scenarios, values = list(true.index), true.to_numpy()


def video(scenario, seed, level):
    if level == "1.00":
        return next(MAIN_VIDEOS.glob(f"gpu*/120f/{scenario}/candidate_{seed:03d}.mp4"))
    return next(PREVIEWS.glob(f"gpu*/{scenario}/candidate_{seed:03d}_t{level}.mp4"))


def signals(scenario, level):
    grids = [fj.first_second_grids(video(scenario, seed, level)) for seed in SEEDS]
    raw = fj.signals_from_grids(grids)
    raw["frozen judge"] = fj.score_from_grids(grids)
    return scenario, level, raw


results = Parallel(n_jobs=4)(delayed(signals)(s, lv) for s in scenarios for lv in LEVELS)
judges = {"most motion (area alone)": "area", "consensus overlap alone": "consensus_overlap",
          "consensus correlation alone": "consensus_corr", "frozen judge (3 signals)": "frozen judge"}
row = {s: i for i, s in enumerate(scenarios)}
lines = ["Step 13 ablation: each signal alone on MAGI-1's previews of the first second. 4.5B, 66 center scenarios x",
         "4 candidates. Gain = pick minus random pick (true main-run scores), 95% CI resampling experiments. Post hoc.", "",
         f"{'judge':28}" + "".join(f"{'t=' + lv:>26}" for lv in LEVELS)]
for label, name in judges.items():
    cells = []
    for level in LEVELS:
        verdict = np.zeros((len(scenarios), len(SEEDS)))
        for scenario, lv, raw in results:
            if lv == level:
                verdict[row[scenario]] = raw[name]
        gain = values[np.arange(len(scenarios)), verdict.argmax(1)] - values.mean(1)
        rng = np.random.default_rng(0)
        boot = [gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(N_BOOT)]
        low, high = np.percentile(boot, [2.5, 97.5])
        cells.append(f"{gain.mean():+6.2f} [{low:+6.2f},{high:+6.2f}]")
    lines.append(f"{label:28}" + "".join(f"{c:>26}" for c in cells))
text = "\n".join(lines) + "\n"
(PROJECT / "outputs/early_guesses/preview_signals.txt").write_text(text)
print(text)
