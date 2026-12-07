"""Equal-compute pruning over every set of 8 of the 16 center seeds, instead of the one set 0-7 (Q3, seed sensitivity).

For each of the C(16, 8) = 12,870 sets of 8 seeds, on the 66 center scenarios of MAGI-1 4.5B:
  prune      the frozen judge, rerun inside the set, keeps its top K at 1 s, scored by the mean 5 s score of the K
  best-of-M  M full videos, picked by the frozen judge (rerun inside the M) or by GeoPhys++ (re-fused inside the M)
Best-of-M averaged over the M-subsets of every 8-set is the average over all M-subsets of the 16 seeds, so it is
computed that way, exactly. Gains are over a random pick, the mean of the 16 seeds of each scenario.
Cost is in A100-hours per scenario, from the chunk timings of the 528 main runs (seeds 0-7), as in the rest of the
report. Seeds 8-15 ran on a busier machine and took longer.

The judge is the frozen judge's own math, with the pairwise overlap and correlation computed once per scenario;
a check first confirms it gives the same scores as prune_early.frozen_judge on random subsets.

    python analysis/equal_compute.py            # sets of 8 (the report's +0.68, row keep = 1, column vs_judge)
    python analysis/equal_compute.py 16         # all 16 candidates (one set)
    python analysis/equal_compute.py 8 16       # sets of 8, best-of-M drawn up to M = 16
    python analysis/equal_compute.py by-n       # keep 1 of N for N = 2..16 against best-of-M at the same cost

Reads the 16-seed scores in outputs/num_candidates/distill_4.5B_16seeds. Its first-second grids are cached there and
rebuilt from the videos (data/videos/distill_4.5B and distill_4.5B_more) if missing, which takes a while.
GeoPhys++ best-of-M needs its members for seeds 8-15 (outputs/num_candidates/geophys_more, not in this
repository). Without them that part is skipped and only the judge's comparisons are computed.
Writes outputs/num_candidates/equal_compute[_16].txt, .csv and .png. Needs the repository root on PYTHONPATH.
"""
import csv
import sys
from itertools import combinations
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P.parent))
from prune_early import frozen_judge as fj          # noqa: E402  (frozen, do not edit)
from prune_early.early_signals import _corr         # noqa: E402

SIXTEEN = P / "outputs/num_candidates/distill_4.5B_16seeds"
OUT = P / "outputs/num_candidates"
N_BOOT = 10000
BY_N = len(sys.argv) > 1 and sys.argv[1] == "by-n"         # Table 3 as a graph, against best-of-M at equal cost
SET = 8 if BY_N or len(sys.argv) == 1 else int(sys.argv[1])
MAXM = int(sys.argv[2]) if len(sys.argv) > 2 else SET                   # best-of-M drawn up to this M
NAME = "equal_compute" + ("" if SET == 8 else f"_{SET}") + ("" if MAXM == SET else f"_m{MAXM}")

scores = pd.read_csv(SIXTEEN / "per_video_scores.csv", index_col=0)
scores.columns = scores.columns.astype(int)
scores = scores[scores.index.str.contains("perspective-center")].dropna()
scenarios = list(scores.index)
true = scores.to_numpy()                                                    # [66, 16]
n, seeds = true.shape
cache = SIXTEEN / "first_second_grids_16seeds.npy"                         # [66, 16, 24, 18, 32], same order
if not cache.exists():
    from joblib import Parallel, delayed
    def one(s):
        return np.stack([fj.first_second_grids(next((P / "data/videos" / ("distill_4.5B" if k < 8 else "distill_4.5B_more"))
                                                    .glob(f"gpu*/120f/{s}/candidate_{k:03d}.mp4"))) for k in range(16)])
    np.save(cache, np.stack(Parallel(n_jobs=8)(delayed(one)(s) for s in scenarios)))
grids = np.load(cache)

members = None                                                              # GeoPhys++ members, [28, 66, 16]
if (OUT / "geophys_more/geophys_members.npy").exists():
    members = []
    for folder, part in ((P / "outputs/magi_4.5B/distill_4.5B_main", range(8)), (OUT / "geophys_more", range(8, 16))):
        table = pd.read_csv(folder / "geophys_scores.csv", index_col=0)
        assert list(table.index) == scenarios and list(map(int, table.columns)) == list(part)
        members.append(np.load(folder / "geophys_members.npy"))
    members = np.concatenate(members, axis=2)
    assert members.shape == (28, n, seeds) and not np.isnan(members).any()

seconds = []
for path in (P / "data/videos/distill_4.5B").glob("gpu*/timing.csv"):
    for row in csv.DictReader(open(path)):
        if row["num_frames"] == "120" and row["scenario_id"] in scenarios:
            seconds.append((float(row["seconds_when_each_chunk_ready"].split("/")[0]), float(row["seconds_total"])))
seconds = np.array(seconds)
f, hours = seconds[:, 0].sum() / seconds[:, 1].sum(), seconds[:, 1].mean() / 3600

# the frozen judge's three signals, from pairwise values computed once
moving = grids[:, :, 1:].astype(np.float32)
maps, areas = moving.sum(2), moving.max(2) > fj.SPEC["area_threshold"]
area = areas.mean((2, 3))
overlap, corr = np.zeros((n, seeds, seeds)), np.zeros((n, seeds, seeds))
for i in range(n):
    for a, b in combinations(range(seeds), 2):
        overlap[i, a, b] = overlap[i, b, a] = (areas[i, a] & areas[i, b]).sum() / max((areas[i, a] | areas[i, b]).sum(), 1)
        corr[i, a, b] = corr[i, b, a] = _corr(maps[i, a], maps[i, b])


def robust_z(values):                                                       # fj.robust_z along the last axis
    median = np.median(values, axis=-1, keepdims=True)
    spread = 1.4826 * np.median(np.abs(values - median), axis=-1, keepdims=True) + 1e-9
    return np.clip((values - median) / spread, -30, 30)


def judge(idx):
    """Frozen-judge scores of the seeds idx, for all scenarios at once, [n, len(idx)]."""
    idx = np.asarray(idx)
    pick = np.ix_(range(n), idx, idx)
    signals = [overlap[pick].sum(2) / (len(idx) - 1), area[:, idx], corr[pick].sum(2) / (len(idx) - 1)]
    return sum(robust_z(s) for s in signals)


def geophys(idx):
    """GeoPhys++ re-fused among the seeds idx; LOWER is better, [n, len(idx)]."""
    votes = members[:, :, np.asarray(idx)]
    return robust_z(votes).sum(0)


rng = np.random.default_rng(0)
for _ in range(20):                                                         # check against the frozen code
    idx = sorted(rng.choice(seeds, rng.integers(2, 17), replace=False))
    for i in rng.choice(n, 5, replace=False):
        assert np.allclose(judge(idx)[i], fj.score_from_grids(list(grids[i, idx]))), (idx, i)
base = true.mean(1)                                                         # a random pick
assert abs((true[np.arange(n), np.array(judge(range(8))).argmax(1)] - true[:, :8].mean(1)).mean() - 4.46) < 0.01



def interval(values):
    boot = np.random.default_rng(1)
    return np.percentile([values[boot.integers(0, n, n)].mean() for _ in range(N_BOOT)], [2.5, 97.5])


if BY_N:
    best = {}                                                               # best-of-M over all M-subsets of 16
    for m in range(1, seeds + 1):
        bj, bg = np.zeros(n), np.zeros(n)
        for subset in combinations(range(seeds), m):
            idx = np.array(subset)
            bj += true[np.arange(n), idx[judge(idx).argmax(1)]] if m > 1 else true[:, idx[0]]
            if members is not None:
                bg += true[np.arange(n), idx[geophys(idx).argmin(1)]] if m > 1 else true[:, idx[0]]
        best[m] = (bj / comb(seeds, m), bg / comb(seeds, m) if members is not None else np.full(n, np.nan))
    curve_j, curve_g = np.stack([best[m][0] for m in best]), np.stack([best[m][1] for m in best])
    rows = []
    for size in range(2, seeds + 1):
        pick = np.zeros(n)
        for subset in combinations(range(seeds), size):                     # keep 1 of every set of `size`
            idx = np.array(subset)
            pick += true[np.arange(n), idx[judge(idx).argmax(1)]]
        pick /= comb(seeds, size)
        cost = size * f + (1 - f)
        bj = np.array([np.interp(cost, np.arange(1, seeds + 1), curve_j[:, i]) for i in range(n)])
        bg = np.array([np.interp(cost, np.arange(1, seeds + 1), curve_g[:, i]) for i in range(n)])
        rows.append(dict(N=size, sets=comb(seeds, size), cost_full_videos=cost, a100_hours=cost * hours,
                         prune=(pick - base).mean(), prune_low=interval(pick - base)[0], prune_high=interval(pick - base)[1],
                         best_of_m_judge=(bj - base).mean(), best_of_m_geophys=(bg - base).mean(),
                         vs_judge=(pick - bj).mean(), vs_judge_low=interval(pick - bj)[0], vs_judge_high=interval(pick - bj)[1],
                         vs_geophys=(pick - bg).mean(), vs_geophys_low=interval(pick - bg)[0], vs_geophys_high=interval(pick - bg)[1]))
        print(size, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gain_by_n.csv", index=False)
    text = (f"Keep 1 of N at 1 s, against best-of-M finishing the same GPU time ({f:.3f} N + {1 - f:.3f} full videos),\n"
            f"averaged over every set of N of the {seeds} seeds, {n} center scenarios. Gains over a random pick.\n"
            "95% CI resampling experiments.\n\n" + table.round(3).to_string(index=False) + "\n")
    (OUT / "gain_by_n.txt").write_text(text)
    print(text)
    plt.rcParams.update({"font.size": 8})
    fig, axis = plt.subplots(figsize=(3.4, 2.4))
    for column, style, color, name, shift in (("prune", "-o", "tab:blue", "Prune at 1 s,\nkeep 1 of N", (5, 0)),
                                              ("best_of_m_geophys", "-s", "gray", "Best-of-M,\nGeoPhys++", (5, 9)),
                                              ("best_of_m_judge", "--^", "tab:orange", "Best-of-M,\nour judge", (5, -11))):
        axis.plot(table.N, table[column], style, ms=3.5, color=color)
        axis.annotate(name, (table.N.iloc[-1], table[column].iloc[-1]), xytext=shift, textcoords="offset points",
                      ha="left", va="center", fontsize=7, color=color)
    axis.axhline(0, color="0.7", lw=0.6)
    axis.set_xlim(1, seeds + 5)
    axis.set_xticks([2, 4, 8, 12, 16])
    axis.set_xlabel("Candidates N (best-of-M at the same GPU time)")
    axis.set_ylabel("Gain over a random pick")
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "gain_by_n.png", dpi=300)
    sys.exit()

# prune: every set of SET seeds, judge inside the set, mean 5 s score of its top K
prune = np.zeros((SET, n))
for subset in combinations(range(seeds), SET):
    idx = np.array(subset)
    order = idx[np.argsort(-judge(idx), axis=1, kind="stable")]
    prune += np.cumsum(true[np.arange(n)[:, None], order], axis=1).T / np.arange(1, SET + 1)[:, None]
prune /= comb(seeds, SET)

# best-of-M: every M-subset of the 16 seeds
best_judge, best_geophys = np.zeros((MAXM, n)), np.zeros((MAXM, n))
for m in range(1, MAXM + 1):
    for subset in combinations(range(seeds), m):
        idx = np.array(subset)
        rows = np.arange(n)
        best_judge[m - 1] += true[rows, idx[judge(idx).argmax(1)]] if m > 1 else true[:, idx[0]]
        if members is not None:
            best_geophys[m - 1] += true[rows, idx[geophys(idx).argmin(1)]] if m > 1 else true[:, idx[0]]
    best_judge[m - 1] /= comb(seeds, m)
    best_geophys[m - 1] = best_geophys[m - 1] / comb(seeds, m) if members is not None else np.nan


def at(cost, curve):                                                        # best-of-M at a cost in full videos
    return np.array([np.interp(cost, np.arange(1, MAXM + 1), curve[:, i]) for i in range(n)])


rows = []
for k in range(1, SET + 1):
    cost = SET * f + k * (1 - f)
    vs_judge, vs_geophys = prune[k - 1] - at(cost, best_judge), prune[k - 1] - at(cost, best_geophys)
    rows.append(dict(keep=k, cost_full_videos=cost, a100_hours=cost * hours, prune_gain=(prune[k - 1] - base).mean(),
                     best_of_m_judge_gain=(at(cost, best_judge) - base).mean(),
                     best_of_m_geophys_gain=(at(cost, best_geophys) - base).mean(),
                     vs_judge=vs_judge.mean(), vs_judge_low=interval(vs_judge)[0], vs_judge_high=interval(vs_judge)[1],
                     vs_geophys=vs_geophys.mean(), vs_geophys_low=interval(vs_geophys)[0], vs_geophys_high=interval(vs_geophys)[1]))
table = pd.DataFrame(rows)
table.to_csv(OUT / f"{NAME}.csv", index=False)
lines = [f"Figure 2 over all {comb(seeds, SET):,} sets of {SET} of the {seeds} seeds, {n} center scenarios, MAGI-1 4.5B.",
         f"first chunk = {f:.3f} of a full video, one full video = {hours * 60:.1f} A100-minutes over {len(seconds)} runs.",
         "Gains over a random pick (mean of the 16 seeds). 95% CI resampling experiments.", "",
         f"best-of-M gain, M = 1..{MAXM}:",
         "  our judge  " + "  ".join(f"{v:+.2f}" for v in (best_judge - base).mean(1)),
         "  GeoPhys++  " + "  ".join(f"{v:+.2f}" for v in (best_geophys - base).mean(1)), "",
         table.round(3).to_string(index=False)]
text = "\n".join(lines) + "\n"
(OUT / f"{NAME}.txt").write_text(text)
print(text)

plt.rcParams.update({"font.size": 8})
fig, axis = plt.subplots(figsize=(3.4, 2.4))
x_prune, x_full = table.a100_hours.to_numpy(), np.arange(1, MAXM + 1) * hours
curves = [(x_prune, table.prune_gain.to_numpy(), "-o", "tab:blue", "Prune at 1 s"),
          (x_full, (best_geophys - base).mean(1), "-s", "gray", "Best-of-M,\nGeoPhys++"),
          (x_full, (best_judge - base).mean(1), "--^", "tab:orange", "Best-of-M,\nour judge")]
for x, y, style, color, name in curves:
    axis.plot(x, y, style, ms=3.5, color=color)
    first = name == "Prune at 1 s"
    shift = {"Prune at 1 s": (-6, 9), "Best-of-M,\nGeoPhys++": (5, -12) if SET == 8 else (5, 6),
             "Best-of-M,\nour judge": (5, 12) if SET == 8 else (5, 0)}[name]
    axis.annotate(name, (x[0], y[0]) if first else (x[-1], y[-1]), xytext=shift,
                  textcoords="offset points", ha="left", va="center", fontsize=7, color=color)
for keep, offset, align in ((1, (6, 7) if SET == 8 else (-5, 0), "left" if SET == 8 else "right"),
                           (SET // 2, (5, 6), "left"), (SET, (5, 0), "left")):
    axis.annotate(f"Top {keep}", (x_prune[keep - 1], table.prune_gain[keep - 1]), xytext=offset,
                  textcoords="offset points", ha=align, va="center", fontsize=7, color="tab:blue")
judge_y = (best_judge - base).mean(1)
marks = ((1, (-3, 8), "right"), (SET // 2, (4, -9) if SET == 8 else (-4, -9), "left" if SET == 8 else "right"),
         (SET, (0, -11) if SET == 8 else (0, 9), "center")) if MAXM == SET else \
        ((1, (-3, 8), "right"), (SET, (4, -9), "left"), (MAXM, (0, -11), "center"))
for m, offset, align in marks:
    axis.annotate(f"M={m}", (x_full[m - 1], judge_y[m - 1]), xytext=offset, textcoords="offset points",
                  ha=align, va="center", fontsize=7, color="0.35")
top, other = table.prune_gain[0], table.best_of_m_judge_gain[0]
axis.axvline(x_prune[0], color="0.5", lw=0.6, ls=":")
axis.annotate("", (x_prune[0], top), (x_prune[0], other), arrowprops=dict(arrowstyle="<->", color="0.3", lw=0.7))
if SET == 8:
    axis.text(x_prune[0] + 0.1, other - 0.12, f"+{top - other:.2f}", ha="left", va="center", fontsize=7)
else:
    axis.text(x_prune[0] - 0.1, (top + other) / 2, f"+{top - other:.2f}", ha="right", va="center", fontsize=7)
axis.axhline(0, color="0.7", lw=0.6)
axis.set_xlim(0, MAXM * hours * 1.25)
axis.set_xlabel("GPU time per scenario (A100-hours)")
axis.set_ylabel("Gain over a random pick")
axis.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / f"{NAME}.png", dpi=300)
