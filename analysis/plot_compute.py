"""Build Figure 2 from the fixed-seed score tables. Arguments: project root, PDF path."""
from itertools import combinations
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = (Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]) / "paper/outputs"   # default: this repository
out = sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parents[1] / "paper/report/figures/compute_fixed.pdf")
folder = root / "magi_4.5B/distill_4.5B_main"
order = pd.read_csv(folder / "geophys_scores.csv", index_col=0)
truth = pd.read_csv(folder / "per_video_scores.csv", index_col=0).loc[order.index, order.columns].to_numpy()
members = np.load(folder / "geophys_members.npy")
random_score = truth.mean()
rows = np.arange(len(truth))
geo = []
for m in range(1, 9):
    picks = []
    for sub in combinations(range(8), m):
        votes = members[:, :, list(sub)]
        middle = np.nanmedian(votes, axis=2, keepdims=True)
        centered = votes - middle
        mad = np.nanmedian(abs(centered), axis=2, keepdims=True)
        score = np.nan_to_num(np.clip(centered / (1.4826 * mad + 1e-9), -30, 30)).sum(axis=0)
        picks.append(truth[rows, np.asarray(sub)[score.argmin(axis=1)]].mean())
    geo.append(np.mean(picks) - random_score)

curve = pd.read_csv(folder / "curve.csv").query("mode == 'resume'")
line = (folder / "judge_baseline.txt").read_text().splitlines()[0]
judge = [float(item.split()[1]) - random_score for item in line.split(": ")[1].split(", ")]
hours = pd.read_csv(root / "num_candidates/equal_compute.csv").iloc[0]
h = hours.a100_hours / hours.cost_full_videos
x = h * np.arange(1, 9)
px = h * curve.cost_full_videos.to_numpy()
gain = curve.pruned - random_score
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
fig, (a, b) = plt.subplots(1, 2, figsize=(3.55, 1.95), sharey=True)
a.plot(x, judge, "^--", color="#b75712", ms=3, label="Best-of-M: ours")
a.plot(x, geo, "s-", color="#777777", ms=2.8, label="Best-of-M: GeoPhys++")
a.plot(px[0], gain.iloc[0], "o", color="#116194", ms=4, label="Prune to one")
a.annotate("", (px[0], gain.iloc[0]), (px[0], np.interp(px[0], x, judge)),
           arrowprops=dict(arrowstyle="<->", lw=.8, color="#222222"))
a.text(px[0]-.12, 3.55, "+1.87", ha="right", fontsize=6.8)
a.set(title="A   Return one video", xlabel="A100-hours", ylabel="Gain over random",
      xticks=[1, 3, 5], ylim=(-.18, 5.15))
fig.subplots_adjust(left=.14, right=.99, top=.72, bottom=.22, wspace=.21)
fig.legend(*a.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5,1.0), ncol=3, frameon=False,
         fontsize=6.7, labelspacing=.2, columnspacing=.7, handlelength=1.3)
b.plot(curve.keep, gain, "o-", color="#116194", ms=3)
b.set(title="B   Retain a batch", xlabel="Videos retained", xticks=[1, 2, 4, 6, 8])
for ax in (a,b):
    ax.set_yticks([0, 2, 4])
    ax.spines[["top","right"]].set_visible(False)
    ax.title.set_fontsize(8.1)
fig.savefig(out, bbox_inches="tight", pad_inches=.02)
