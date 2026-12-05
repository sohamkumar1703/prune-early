"""Table 2. Gain over a random pick for each physics category, keeping K = 1, 2 or 4 of 8 candidates
after the first second, on the 528 main-run videos. For K > 1 the score is the mean Physics-IQ score of the kept
candidates once they are finished, the expected score of a random pick among them.

    python analysis/category_by_k.py

Writes outputs/magi_4.5B/distill_4.5B_main/category_by_k.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
import sys
MAIN = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / "outputs/magi_4.5B/distill_4.5B_main"   # or outputs/judge_v2/main (judge v2)
N_BOOT = 10000

true = pd.read_csv(MAIN / "per_video_scores.csv", index_col=0)
judge = pd.read_csv(MAIN / "judge_scores.csv", index_col=0)
geophys = pd.read_csv(MAIN / "geophys_scores.csv", index_col=0)
scenarios, seeds = list(geophys.index), list(geophys.columns)
true = true.loc[scenarios, seeds].to_numpy()
judge = judge.loc[scenarios, seeds].to_numpy()
rows = np.arange(len(scenarios))


def interval(values):
    rng = np.random.default_rng(0)
    boot = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(N_BOOT)]
    return np.percentile(boot, [2.5, 97.5])


labels = pd.read_csv(PROJECT.parent / "external/physics-IQ-benchmark/descriptions/descriptions_original.csv")
category = {s[:4]: c for s, c in zip(labels["scenario"], labels["category"])}
groups = np.array([category[s[:4]] for s in scenarios])
order = np.argsort(-judge, axis=1, kind="stable")
gains = {}
for keep in (1, 2, 4):
    gains[keep] = true[rows[:, None], order[:, :keep]].mean(1) - true.mean(1)     # mean of the kept candidates
gains["oracle"] = true.max(1) - true.mean(1)

lines = ["Gain over random by physics category, MAGI-1 4.5B, 8 candidates, judge keeps K at 1 s, mean score",
         "of the kept candidates. 95% CI resampling experiments (one center scenario per experiment).", "",
         f"{'category':16} {'exp':>3}  " + "  ".join(f"{'K=' + str(k) if k != 'oracle' else 'oracle':>22}" for k in gains)]
for name in ["all"] + sorted(set(groups), key=lambda c: -(groups == c).sum()):
    mask = np.ones(len(groups), bool) if name == "all" else groups == name
    cells = []
    for values in gains.values():
        low, high = interval(values[mask])
        cells.append(f"{values[mask].mean():+6.2f} [{low:+6.2f},{high:+6.2f}]")
    lines.append(f"{name:16} {mask.sum():>3}  " + "  ".join(f"{c:>22}" for c in cells))
text = "\n".join(lines) + "\n"
(MAIN / "category_by_k.txt").write_text(text)
print(text)
