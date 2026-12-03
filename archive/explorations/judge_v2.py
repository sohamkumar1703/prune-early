"""The MAGI-1 judge chosen on 24B graded with the official Physics-IQ Verified scorer (step 24b), and every
judge-dependent number of the midway report recomputed with it. The old frozen judge stays in prune_early/.

Judge v2 = robust z (median/MAD, clipped to +-30) of three pixel-motion signals over the first second, summed:
  + consensus_corr  + amount_first_half  - corr_with_past       (higher total = keep)

    python archive/explorations/judge_v2.py
then
    python analysis/compare_main.py outputs/judge_v2/main
    python analysis/category_by_k.py outputs/judge_v2/main

Writes outputs/judge_v2/judge_v2_summary.txt, and in outputs/judge_v2/main/: judge_scores.csv (v2 verdicts),
judge_baseline.txt (best-of-M picked by v2), plus links to the main run's scores and GeoPhys++ files.
"""
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(P / "external" / "GeoPhys"), str(P)]
from prune_early import early_signals as es    # noqa: E402

V2 = (("consensus_corr", 1), ("amount_first_half", 1), ("corr_with_past", -1))
OUT, MAIN, N_BOOT = P / "outputs/judge_v2", P / "outputs/magi_4.5B/distill_4.5B_main", 10000
step3 = np.load(P / "outputs/signals_24B/motion_grids.npz")
number = {s[:4]: i for i, s in enumerate(step3["scenarios"])}


def verdict(grids, scen):
    """grids: [scenarios, candidates, frames, 18, 32] uint8 (fraction x 255). Higher = keep."""
    pool = es.pixel_motion_signals(grids, step3["past"][[number[s[:4]] for s in scen]], 1.0)
    return sum(sign * pool[f"pixel motion {name}"] for name, sign in V2)


def experiment(s):
    return s.split("_", 2)[2]


def ci(gain, scen):
    exp = np.array([experiment(s) for s in scen])
    groups = [np.where(exp == e)[0] for e in np.unique(exp)]
    rng = np.random.default_rng(0)
    boot = [np.concatenate([gain[groups[g]] for g in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(N_BOOT)]
    return np.percentile(boot, [2.5, 97.5])


def row(label, true, v, scen):
    pick = true[np.arange(len(true)), v.argmax(1)]
    gain = pick - true.mean(1)
    low, high = ci(gain, scen)
    return pick, f"{label:34s} random {true.mean():6.2f}  pick {pick.mean():6.2f}  oracle {true.max(1).mean():6.2f}  gain {gain.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


lines = ["Judge v2: + consensus_corr, + amount_first_half, - corr_with_past (chosen on 24B, official scores)", ""]

# 4.5B, 16 seeds (seeds 0-7 = the main run)
s16 = pd.read_csv(P / "outputs/num_candidates/distill_4.5B_16seeds/per_video_scores.csv", index_col=0)
s16.columns = s16.columns.astype(int)
s16 = s16[s16.index.str.contains("perspective-center")].dropna()
scen16, true16 = list(s16.index), s16.to_numpy()
grids16 = (np.load(P / "outputs/num_candidates/distill_4.5B_16seeds/first_second_grids_16seeds.npy") * 255).round().astype(np.uint8)

v_main = verdict(grids16[:, :8], scen16)
_, text = row("4.5B seeds 0-7 (Table 1)", true16[:, :8], v_main, scen16); lines.append(text)
_, text = row("4.5B seeds 8-15", true16[:, 8:], verdict(grids16[:, 8:], scen16), scen16); lines.append(text)

# 24B, Table 1 (official scores) and released scores for reference
released = pd.read_csv(P / "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv")
scen24 = list(released.scenario_id)
official = pd.read_csv(P / "outputs/magi_24B/magi24b/per_video_scores.csv", index_col=0)
official.columns = official.columns.astype(int)
att = step3["attempts"][[list(step3["scenarios"]).index(s) for s in scen24]]
v24 = verdict(att, scen24)
_, text = row("24B, official scores (Table 1)", official.loc[scen24, list(range(16))].to_numpy(float), v24, scen24); lines.append(text)
_, text = row("24B, GeoPhys released scores", released.iloc[:, 1:17].to_numpy(float), v24, scen24); lines.append(text)

# Table 3: seeds 0..N-1
lines += ["", "Table 3, seeds 0 to N-1 (judge rerun on exactly those N)"]
for n in (2, 4, 8, 12, 16):
    t = true16[:, :n]
    _, text = row(f"N = {n:2d}", t, verdict(grids16[:, :n], scen16), scen16)
    lines.append(text + f"  oracle gain {(t.max(1) - t.mean(1)).mean():+.2f}")

# main-run folder for analysis/compare_main.py and analysis/category_by_k.py
folder = OUT / "main"
judge = pd.DataFrame(v_main, index=scen16, columns=[str(k) for k in range(8)])
judge.to_csv(folder / "judge_scores.csv")
for name in ("per_video_scores.csv", "geophys_scores.csv", "geophys_members.npy"):
    link = folder / name
    if not link.exists():
        os.symlink(MAIN / name, link)

# best-of-M picked by judge v2 (every subset of M of the 8; the judge is rerun on the subset), for Figure 2
true8, rows = true16[:, :8], np.arange(len(scen16))
best = {}
for m in range(1, 9):
    picks = []
    for sub in combinations(range(8), m):
        sub = list(sub)
        if m == 1:
            picks.append(true8[:, sub[0]])
        else:
            picks.append(true8[rows, np.array(sub)[verdict(grids16[:, sub], scen16).argmax(1)]])
    best[m] = np.mean(picks, 0)
(folder / "judge_baseline.txt").write_text(
    "best-of-M picked by judge v2: " + ", ".join(f"M={m} {best[m].mean():.2f}" for m in range(1, 9)) + "\n")
f = float(open(MAIN / "comparison.txt").readline().split("first chunk = ")[1].split()[0])
cost = 8 * f + (1 - f)
low_m, w = int(np.floor(cost)), cost - int(np.floor(cost))
diff = true8[rows, v_main.argmax(1)] - ((1 - w) * best[low_m] + w * best[low_m + 1])
low, high = ci(diff, scen16)
lines += ["", f"keep 1 of 8 (cost {cost:.2f}) minus best-of-M picked by judge v2: {diff.mean():+.2f} [{low:+.2f}, {high:+.2f}]"]
text = "\n".join(lines) + "\n"
(OUT / "judge_v2_summary.txt").write_text(text)
print(text)
