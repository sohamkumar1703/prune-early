"""The main result (Table 1 and the pruning curve). Compares the frozen judge at 1 s with a random pick,
the oracle and GeoPhys++, and compares pruning with best-of-M at equal GPU time. Pruning keeps the judge's top K
at 1 s and is scored by the mean Physics-IQ score of the K finished candidates.

    python analysis/compare_main.py outputs/magi_4.5B/distill_4.5B_main

Reads per_video_scores.csv, judge_scores.csv and geophys_scores.csv in that folder, and the chunk timings.
Writes comparison.txt, curve.csv and curve.png there.
Cost is counted in full videos. With f the share of a run spent on the first second, keeping K of N costs
N*f + K*(1-f) if the kept candidates resume, and N*f + K if they restart.
"""
import csv
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
N_BOOT = 10000


def interval(values):
    rng = np.random.default_rng(0)
    boot = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(N_BOOT)]
    return np.percentile(boot, [2.5, 97.5])


folder = Path(sys.argv[1])
videos = PROJECT / "data/videos/distill_4.5B"
true = pd.read_csv(folder / "per_video_scores.csv", index_col=0)
judge = pd.read_csv(folder / "judge_scores.csv", index_col=0)
geophys = pd.read_csv(folder / "geophys_scores.csv", index_col=0)
scenarios = list(geophys.index)
seeds = list(geophys.columns)
true = true.loc[scenarios, seeds].to_numpy()
judge = judge.loc[scenarios, seeds].to_numpy()
fused = geophys.to_numpy()
assert not np.isnan(true).any() and not np.isnan(judge).any()
n, c = true.shape
rows = np.arange(n)
members_file = folder / "geophys_members.npy"
members = np.load(members_file) if members_file.exists() else None


def geophys_pick(scenario, survivors):
    """GeoPhys++ among survivors only, as in notebook 5. LOWER is better. Index into survivors."""
    if members is None:
        return int(np.argmin(fused[scenario, survivors]))
    votes = members[:, scenario][:, survivors]
    median = np.nanmedian(votes, axis=1, keepdims=True)
    spread = 1.4826 * np.nanmedian(np.abs(votes - median), axis=1, keepdims=True) + 1e-9
    return int(np.nan_to_num(np.clip((votes - median) / spread, -30, 30)).sum(0).argmin())


seconds = []
for path in videos.glob("gpu*/timing.csv"):
    for row in csv.DictReader(open(path)):
        if row["num_frames"] == "120" and row["scenario_id"] in scenarios and int(row["seed"]) in map(int, seeds):
            seconds.append((float(row["seconds_when_each_chunk_ready"].split("/")[0]), float(row["seconds_total"])))
seconds = np.array(seconds)
f = seconds[:, 0].sum() / seconds[:, 1].sum()
hours = seconds[:, 1].mean() / 3600            # A100-hours of one full video, for the figure's x-axis

random_pick = true.mean(1)
order = np.argsort(-judge, axis=1, kind="stable")
judge_pick = true[rows, order[:, 0]]
geophys_full = np.array([true[i, geophys_pick(i, np.arange(c))] for i in rows])
oracle = true.max(1)


def line(name, values):
    gain = values - random_pick
    low, high = interval(gain)
    return f"{name:28s} {values.mean():6.2f}   gain {gain.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


same = (order[:, 0] == np.array([geophys_pick(i, np.arange(c)) for i in rows])).mean()
gap = geophys_full - judge_pick
low, high = interval(gap)
lines = [f"{n} scenarios x {c} seeds | first chunk = {f:.3f} of a full video | members: {members is not None}",
         f"one full video = {hours * 60:.1f} A100-minutes over {len(seconds)} runs",
         f"random                       {random_pick.mean():6.2f}",
         line("judge at 1 s", judge_pick), line("GeoPhys++ at 5 s", geophys_full),
         f"oracle                       {oracle.mean():6.2f}",
         f"GeoPhys++ minus judge        {gap.mean():+.2f} [{low:+.2f}, {high:+.2f}]",
         f"same pick                    {same:.1%}"]


def best_of(m):
    """Expected GeoPhys++ pick among every subset of m full videos, per scenario."""
    subsets = [list(s) for s in combinations(range(c), m)]
    return np.array([np.mean([true[i, s[geophys_pick(i, np.array(s))]] for s in subsets]) for i in rows])


full = {m: best_of(m) for m in range(1, c + 1)}


def equal_compute(cost):
    low_m = min(int(np.floor(cost)), c)
    weight = cost - low_m
    return full[low_m] if low_m == c else (1 - weight) * full[low_m] + weight * full[low_m + 1]


curve = []
for keep in range(1, c + 1):
    pruned = true[rows[:, None], order[:, :keep]].mean(1)          # mean 5 s score of the kept candidates
    for mode, cost in (("resume", c * f + keep * (1 - f)), ("restart", c * f + keep)):
        if cost > c:
            continue
        gain = pruned - equal_compute(cost)
        low, high = interval(gain)
        curve.append(dict(keep=keep, mode=mode, cost_full_videos=cost, saved=1 - cost / c, pruned=pruned.mean(),
                          best_of_m=equal_compute(cost).mean(), gain=gain.mean(), low=low, high=high))
curve = pd.DataFrame(curve)
curve.to_csv(folder / "curve.csv", index=False)
text = "\n".join(lines) + "\n\n" + curve.round(3).to_string(index=False) + "\n"
(folder / "comparison.txt").write_text(text)
print(text)

plt.rcParams.update({"font.size": 8})          # drawn at column width, so the text prints at its true size
fig, axis = plt.subplots(figsize=(3.4, 2.4))
part = curve[curve["mode"] == "resume"]            # the figure shows survivors that keep running (restart is in curve.csv)
share = lambda videos: np.asarray(videos) * hours     # GPU time in A100-hours per scenario
base = random_pick.mean()                          # every line is shown as gain over a random pick
lines = [(share(part.cost_full_videos), part.pruned - base, "-o", "tab:blue", "Prune at 1 s")]
lines.append((share(np.arange(1, c + 1)), np.array([full[m].mean() for m in range(1, c + 1)]) - base, "-s", "gray",
              "Best-of-M,\nGeoPhys++"))
baseline = folder / "judge_baseline.txt"       # best-of-M picked by our own judge, written by analysis/judge_baseline.py
ours = None
if baseline.exists():
    ours = np.array([float(v.split()[1]) for v in baseline.read_text().split("\n")[0].split(": ")[1].split(", ")])
    lines.append((share(np.arange(1, c + 1)), ours - base, "--^", "tab:orange", "Best-of-M,\nour judge"))
for x, y, style, color, name in lines:
    axis.plot(x, y, style, ms=3.5, color=color)
    axis.annotate(name, (x[-1] if name != "Prune at 1 s" else x[0], y.iloc[0] if name == "Prune at 1 s" else y[-1]),
                  xytext=(-6, 9) if name == "Prune at 1 s" else (5, 0), textcoords="offset points",
                  ha="left", va="center", fontsize=7, color=color)
for keep, offset, align in ((1, (-5, 0), "right"), (4, (5, 6), "left"), (8, (5, 0), "left")):
    point = part[part.keep == keep].iloc[0]
    axis.annotate(f"Top {keep}", (share(point.cost_full_videos), point.pruned - base), xytext=offset,
                  textcoords="offset points", ha=align, va="center", fontsize=7, color="tab:blue")
for m, offset, align in ((1, (-3, 8), "right"), (4, (-4, 8), "right"), (8, (-6, 0), "right")):  # M of both best-of-M lines
    y = (ours[m - 1] if ours is not None else full[m].mean()) - base
    axis.annotate(f"M={m}", (share(m), y), xytext=offset, textcoords="offset points",
                  ha=align, va="center", fontsize=7, color="0.35")
first = part[part.keep == 1].iloc[0]                # the main budget: keep 1 of c
x1 = share(first.cost_full_videos)
axis.axvline(x1, color="0.5", lw=0.6, ls=":")
if ours is not None:
    other = np.interp(first.cost_full_videos, np.arange(1, c + 1), ours) - base
    axis.annotate("", (x1, first.pruned - base), (x1, other), arrowprops=dict(arrowstyle="<->", color="0.3", lw=0.7))
    axis.text(x1 - 0.08, (first.pruned - base + other) / 2, f"+{first.pruned - base - other:.2f}", ha="right", va="center", fontsize=7)
axis.axhline(0, color="0.7", lw=0.6)
axis.set_xlim(0, c * hours * 1.25)
axis.set_xlabel("GPU time per scenario (A100-hours)")
axis.set_ylabel("Gain over a random pick")
axis.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(folder / "curve.png", dpi=300)
