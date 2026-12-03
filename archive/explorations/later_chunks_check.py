"""Does the judge still work on LATER chunks? A cheap check before trying chunk-by-chunk search with MAGI-1.

Uses the 5 s videos we already have (no new generation). The judge is the frozen recipe (consensus_overlap + area +
consensus_corr, unchanged), computed on one window of frames at a time:
  A. each chunk alone: the judge sees only second c (frames 24(c-1) .. 24c), c = 1..5
  B. search after pruning: keep the best K=4 of 8 by the first second, then pick 1 of those 4 using chunk c alone
     (consensus computed among the 4 survivors only, as in a search where survivors compete)
     compared with: the first-second winner, and a random survivor
MAGI-1 4.5B: 66 center scenarios x 8 seeds, all 5 chunks. MAGI-1 24B: 198 x 16, but its saved grids stop at 2.5 s,
so only chunks 1 and 2 (judge chosen on 24B: in-sample there).
Gain = pick minus the mean of all candidates (a random pick of the full set). 95% CI resampling experiments.

    python archive/explorations/later_chunks_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "external" / "GeoPhys"), str(PROJECT)]
from prune_early import early_signals as es          # noqa: E402

FROZEN = ["consensus_overlap", "area", "consensus_corr"]
KEEP, N_BOOT = 4, 10000


def experiment_of(scenario):
    return scenario.split("_", 2)[2].removesuffix(".mp4")


def judge_window(grids, past, start, stop):
    """frozen-judge score using frames start..stop-1 only. pixel_motion_signals skips the first frame it is given,
    so one extra frame is prepended."""
    window = grids[:, :, max(start - 1, 0):stop]
    if start == 0:
        window = np.concatenate([np.zeros_like(window[:, :, :1]), window], 2)
    pool = es.pixel_motion_signals(window, past, window.shape[2] / 24)
    return sum(pool[f"pixel motion {k}"] for k in FROZEN)


def interval(values, experiments, rng):
    groups = [np.where(experiments == e)[0] for e in sorted(set(experiments))]
    boot = [values[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].mean()
            for _ in range(N_BOOT)]
    return np.percentile(boot, [2.5, 97.5])


def fmt(values, exp, rng):
    low, high = interval(values, exp, rng)
    return f"{values.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


def check(label, grids, true, past, exp, chunks, rng):
    rows = np.arange(len(true))
    random_all = true.mean(1)
    lines = [f"{label} ({true.shape[0]} scenarios x {true.shape[1]} candidates)",
             f"  best possible pick                        {(true.max(1) - random_all).mean():+.2f}",
             "  A. judge on ONE chunk only"]
    first = judge_window(grids, past, 0, 24)
    for c in chunks:
        score = first if c == 1 else judge_window(grids, past, 24 * (c - 1), 24 * c)
        lines.append(f"     second {c} alone                           {fmt(true[rows, score.argmax(1)] - random_all, exp, rng)}")
    # B. keep the best KEEP by the first second, then choose among them with a later chunk
    kept = np.argsort(-first, 1, kind="stable")[:, :KEEP]
    kept_true = true[rows[:, None], kept]
    sub = grids[rows[:, None], kept]
    lines.append(f"  B. keep best {KEEP} by second 1, then pick 1 of those {KEEP}")
    lines.append(f"     pick = first-second winner                {fmt(kept_true[:, 0] - random_all, exp, rng)}")
    lines.append(f"     pick = random survivor                    {fmt(kept_true.mean(1) - random_all, exp, rng)}")
    for c in chunks:
        if c == 1:
            continue
        score = judge_window(sub, past, 24 * (c - 1), 24 * c)
        lines.append(f"     pick by second {c} among survivors        {fmt(kept_true[rows, score.argmax(1)] - random_all, exp, rng)}")
    lines.append(f"     best survivor (ceiling)                   {(kept_true.max(1) - random_all).mean():+.2f}")
    return lines


rng = np.random.default_rng(0)
table_24b = pd.read_csv(PROJECT / "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv")
scen_24b = list(table_24b["scenario_id"])
saved = np.load(PROJECT / "outputs/signals_24B/motion_grids.npz")
number_24b = {s[:4]: i for i, s in enumerate(scen_24b)}

main = pd.read_csv(PROJECT / "outputs/magi_4.5B/distill_4.5B_main/per_video_scores.csv", index_col=0)
main = main[main.index.str.contains("perspective-center")].dropna()
grids_45 = np.load(PROJECT / "outputs/magi_4.5B/distill_4.5B_main/motion_grids_5s.npz")["attempts"]
past_45 = saved["past"][[number_24b[s[:4]] for s in main.index]]

lines = ["Does the frozen judge still pick better videos from LATER chunks? Gain = pick minus random pick, "
         "95% CI resampling experiments.", ""]
lines += check("MAGI-1 4.5B", grids_45, main.to_numpy(), past_45,
               np.array([experiment_of(s) for s in main.index]), range(1, 6), rng)
lines.append("")
lines += check("MAGI-1 24B (judge chosen here, so in-sample; grids stop at 2.5 s)", saved["attempts"],
               table_24b.iloc[:, 1:17].to_numpy(), saved["past"],
               np.array([experiment_of(s) for s in scen_24b]), range(1, 3), rng)
text = "\n".join(lines) + "\n"
(PROJECT / "outputs/pooled_check/later_chunks.txt").write_text(text)
print(text)
