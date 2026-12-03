"""Table 6. The frozen judge on each camera view (left, center, right) of MAGI-1 4.5B, 8 candidates, first second.

    python analysis/side_views_table.py

Reads the side-view scores in outputs/side_cameras/distill_4.5B_sides and the main run for the center view.
Writes outputs/side_cameras/side_views_table.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
N_BOOT = 10000


def load(folder):
    true = pd.read_csv(folder / "per_video_scores.csv", index_col=0)
    judge = pd.read_csv(folder / "judge_scores.csv", index_col=0)
    true.columns = judge.columns = [int(c) for c in true.columns]
    seeds = list(range(8))
    true, judge = true[seeds].dropna(), judge[seeds].dropna()
    keep = true.index.intersection(judge.index)
    return true.loc[keep], judge.loc[keep]


def row(name, true, judge):
    t, j = true.to_numpy(), judge.to_numpy()
    rows = np.arange(len(t))
    pick = t[rows, j.argmax(1)]
    gain = pick - t.mean(1)
    exp = np.array([s.split("_", 2)[2] for s in true.index])            # all views of an experiment resampled together
    groups = [np.where(exp == e)[0] for e in np.unique(exp)]
    rng = np.random.default_rng(0)
    boot = [np.concatenate([gain[groups[g]] for g in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(N_BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return (f"{name:7s} {len(t):3d}  random {t.mean():6.2f}  judge {pick.mean():6.2f}  oracle {t.max(1).mean():6.2f}  "
            f"gain {gain.mean():+.2f} [{low:+.2f}, {high:+.2f}]")


side_t, side_j = load(P / "outputs/side_cameras/distill_4.5B_sides")
main_t, main_j = load(P / "outputs/magi_4.5B/distill_4.5B_main")
main_t = main_t[main_t.index.str.contains("perspective-center")]
main_j = main_j.loc[main_t.index]
lines = ["Frozen judge on each camera view, MAGI-1 4.5B, 8 candidates (seeds 0-7). 95% CI resampling experiments", ""]
for view in ("left", "right"):
    m = side_t.index.str.contains(f"perspective-{view}")
    lines.append(row(view, side_t[m], side_j.loc[side_t.index[m]]))
lines.append(row("center", main_t, main_j))
lines.append(row("sides", side_t, side_j.loc[side_t.index]))
allt, allj = pd.concat([side_t, main_t]), pd.concat([side_j.loc[side_t.index], main_j])
lines.append(row("all 3", allt, allj))
text = "\n".join(lines) + "\n"
(P / "outputs/side_cameras/side_views_table.txt").write_text(text)
print(text)
