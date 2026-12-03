"""Poster figures from the numbers in the final report and outputs/ (no new results).

    python poster/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
INK, KEEP, FIRST, GRAY, LIGHT = "#1F2A44", "#2A6FB0", "#E0882D", "#9AA0A6", "#D5D8DC"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", transparent=False, facecolor="white")
    plt.close(fig)


# Q1: quality of the pick at 1 s on MAGI-1 4.5B (Table 1, 8 candidates, seeds 0-7)
rows = [("TRAJAN", 40.71), ("V-JEPA 2 surprise", 43.99), ("Proprio", 44.38), ("VideoScore2", 44.45),
        ("Random pick", 44.51), ("GeoPhys++ (1 s)", 45.29), ("Moving area", 46.26),
        ("Consensus overlap", 47.44), ("Consensus correlation", 47.87), ("Our judge", 48.97), ("Oracle", 58.76)]
fig, ax = plt.subplots(figsize=(6.0, 4.9))
names, vals = zip(*rows)
colors = [KEEP if n == "Our judge" else (LIGHT if n == "Oracle" else (INK if n == "Random pick" else GRAY)) for n in names]
ax.barh(range(len(rows)), [v - 38 for v in vals], left=38, color=colors, height=0.66)
for i, v in enumerate(vals):
    ax.text(v + 0.25, i, f"{v:.2f}", va="center", fontsize=14, color=INK,
            fontweight="bold" if names[i] == "Our judge" else "normal")
ax.axvline(44.51, color=INK, lw=1, ls="--")
ax.set_yticks(range(len(rows)), names)
ax.set_xlim(38, 62)
ax.set_xlabel("Score of the picked video (full 5 s)")
for t in ax.get_yticklabels():
    if t.get_text() == "Our judge":
        t.set_fontweight("bold")
save(fig, "fig_q1.png")

# Q2: gain vs number of candidates, 200 random seed subsets per N (outputs/num_candidates/by_candidates_equal.txt)
N = [2, 4, 8, 12, 16]
mean, lo, hi = [1.35, 1.63, 2.48, 2.79, 3.29], [0.57, 0.72, 1.02, 0.76, 0.66], [2.13, 2.52, 3.81, 4.61, 5.80]
fixed = [1.69, 1.86, 4.46, 3.52, 3.29]
fig, ax = plt.subplots(figsize=(5.2, 3.9))
ax.fill_between(N, lo, hi, color=KEEP, alpha=0.15, lw=0, label="95% interval")
ax.plot(N, mean, "-o", color=KEEP, lw=2.5, ms=7, label="Random seed sets")
ax.plot(N, fixed, "--D", color=FIRST, lw=2, ms=6, label="Seeds 0 to N−1 (old)")
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_xticks(N)
ax.set_xlabel("Candidates per experiment (N)")
ax.set_ylabel("Gain")
ax.set_ylim(-0.3, 7.6)
ax.legend(frameon=False, fontsize=12, loc="upper left")
save(fig, "fig_q2.png")

# Q6: camera views (outputs/side_cameras/side_views_table.txt)
views = [("Left", 2.25, 0.31, 4.31), ("Center", 4.46, 2.49, 6.61), ("Right", 4.76, 2.90, 6.83), ("All 3", 3.82, 2.45, 5.24)]
fig, ax = plt.subplots(figsize=(3.9, 3.9))
for i, (n, g, l, h) in enumerate(views):
    ax.bar(i, g, color=KEEP if n != "All 3" else INK, width=0.6)
    ax.errorbar(i, g, yerr=[[g - l], [h - g]], color=INK, capsize=5, lw=1.2)
    ax.text(i, h + 0.25, f"+{g:.2f}", ha="center", fontsize=14, color=INK)
ax.set_xticks(range(len(views)), [v[0] for v in views])
ax.set_ylabel("Gain")
ax.set_ylim(0, 8.2)
save(fig, "fig_q6.png")

# Q5: earlier guesses of the first second (final report Table 5)
tau = ["0.02", "0.10", "0.30", "1.00"]
gain, saved = [3.02, 4.17, 3.55, 4.46], [84, 76, 64, 48]
fig, ax = plt.subplots(figsize=(4.6, 3.6))
ax.bar(range(4), gain, color=[FIRST, FIRST, FIRST, KEEP], width=0.6)
for i, (g, s) in enumerate(zip(gain, saved)):
    ax.text(i, g + 0.15, f"+{g:.2f}", ha="center", fontsize=12, color=INK)
    ax.text(i, 0.35, f"saves\n{s}%", ha="center", fontsize=11, color="white", fontweight="bold")
ax.set_xticks(range(4), [f"τ={t}" for t in tau])
ax.set_ylabel("Gain over random pick")
ax.set_ylim(0, 5.4)
save(fig, "fig_q5.png")

# Q4: other families (final report Q4 and research log)
fam = [("MAGI-1, frozen", 4.46, KEEP), ("Wan 2.2, re-chosen", 2.60, KEEP),
       ("Cosmos3, re-chosen", 0.78, GRAY), ("Kandinsky, frozen", 0.39, GRAY),
       ("Cosmos3-Nano, frozen", 0.11, GRAY), ("Wan 5B, frozen", -3.95, FIRST)]
fig, ax = plt.subplots(figsize=(4.4, 4.1))
for i, (n, g, c) in enumerate(fam):
    ax.barh(i, g, color=c, height=0.62)
    ax.text(g + (0.2 if g >= 0 else -0.2), i, f"{g:+.2f}", va="center", ha="left" if g >= 0 else "right", fontsize=14, color=INK)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(range(len(fam)), [f[0] for f in fam])
ax.invert_yaxis()
ax.set_xlim(-7, 7)
ax.set_xlabel("Gain")
save(fig, "fig_q4.png")
print("figures written to", OUT)
