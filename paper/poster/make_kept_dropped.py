"""Poster slide 7, right chart: mean score of the candidates the judge keeps at 1 s (its top K of 8) against the mean
score of the ones it stops, for K = 1 to 8, on the same GPU-compute axis as curve.png. No new results, only the
official scores and the frozen judge's scores of the 4.5B main run (66 center scenarios x seeds 0-7).

    python poster/make_kept_dropped.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "outputs/magi_4.5B/distill_4.5B_main"
true = pd.read_csv(RUN / "per_video_scores.csv", index_col=0)
true = true[true.index.str.contains("center")].dropna()
judge = pd.read_csv(RUN / "judge_scores.csv", index_col=0).loc[true.index]
cost = pd.read_csv(RUN / "curve.csv").query("mode == 'resume'").set_index("keep").cost_full_videos

order = np.argsort(-judge.values, axis=1, kind="stable")          # best first, as the frozen judge ranks them
ranked = np.take_along_axis(true.values, order, axis=1)
K = np.arange(1, 9)
kept = [ranked[:, :k].mean(1).mean() for k in K]
dropped = [ranked[:, k:].mean(1).mean() for k in K[:-1]]
oracle = true.values.max(1).mean()
for k, a, b in zip(K, kept, dropped + [np.nan]):
    print(f"K={k}  cost {cost[k]:.2f}  kept {a:.2f}  not kept {b:.2f}")

plt.rcParams.update({"font.size": 10.5})       # same size as curve_poster.png
fig, axis = plt.subplots(figsize=(3.4, 2.5))
axis.plot(cost[K], kept, "-o", ms=4, color="tab:blue", label="Kept (judge's top K)")
axis.plot(cost[K[:-1]], dropped, "-v", ms=4, color="#C00000", label="Stopped (the rest)")
axis.axhline(oracle, color="gray", ls=":", label="Oracle")
axis.axhline(kept[-1], color="black", lw=0.8, ls="--", label="Random pick")
for k, xy, ha, va in ((1, (-6, -4), "right", "top"), (4, (4, 6), "center", "bottom"), (8, (0, 6), "center", "bottom")):
    axis.annotate(f"K={k}", (cost[k], kept[k - 1]), textcoords="offset points", xytext=xy, ha=ha, va=va, fontsize=10)   # K=1 below left, clear of the legend
axis.set_xlim(0.65, 8.35)
axis.set_xticks(range(1, 9))
axis.set_xlabel("GPU compute (full videos)")
axis.set_ylabel("Mean Physics-IQ")
axis.spines[["top", "right"]].set_visible(False)
axis.legend(frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(0, 1.0))
fig.tight_layout()
fig.savefig(HERE / "kept_dropped.png", dpi=300)
print("wrote", HERE / "kept_dropped.png")
