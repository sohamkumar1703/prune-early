"""The other direction: choose the judge's signals on MAGI-1 4.5B, test on MAGI-1 24B. A check, the frozen judge is unchanged.

Same greedy recipe as archive/explorations/signal_count_check.py (3 signals from the 11 pixel-motion signals, by within-scenario rank
agreement with the true score), only the roles of the two model sizes are swapped:
  1. choose on all 66 x 8 of our 4.5B videos, test on all 198 x 16 24B videos (new model, same experiments)
  2. the same choice, tested only on the 24B left and right cameras (views the choice never saw)
  3. choose on 4.5B for half of the experiments, test on 24B for the other half, 10 halvings both ways
     (new model and new experiments; the forward direction, 24B -> 4.5B, done the same way for comparison)
Gain = the judge's single pick minus a random pick. 95% CI resampling experiments.

    python archive/explorations/reverse_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "external" / "GeoPhys"), str(PROJECT)]
from prune_early import early_signals as es          # noqa: E402

MAIN = PROJECT / "outputs/magi_4.5B/distill_4.5B_main"
OUT = PROJECT / "outputs/pooled_check"
K, REPEATS, N_BOOT = 3, 10, 10000
FROZEN = [("consensus_overlap", 1), ("area", 1), ("consensus_corr", 1)]


def experiment_of(scenario):
    return scenario.split("_", 2)[2].removesuffix(".mp4")


def agreement(verdict, true, rows):
    r1 = np.argsort(np.argsort(verdict[rows], 1), 1).astype(float)
    r2 = np.argsort(np.argsort(true[rows], 1), 1).astype(float)
    r1 -= r1.mean(1, keepdims=True); r2 -= r2.mean(1, keepdims=True)
    return np.mean((r1 * r2).sum(1) / np.sqrt((r1 ** 2).sum(1) * (r2 ** 2).sum(1)))


def choose(pool, true, tune, how_many=K):
    verdict, used = np.zeros(true.shape), []
    for _ in range(how_many):
        _, name, sign = max((agreement(verdict + s * table, true, tune), n, s)
                            for n, table in pool.items() for s in (1, -1)
                            if n not in [u for u, _ in used])
        verdict = verdict + sign * pool[name]
        used.append((name, sign))
    return used


def gains(choice, pool, true):
    verdict = sum(sign * pool[name] for name, sign in choice)
    return true[np.arange(len(true)), verdict.argmax(1)] - true.mean(1)


def interval(values, experiments, rng):
    groups = [np.where(experiments == e)[0] for e in sorted(set(experiments))]
    boot = [values[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].mean()
            for _ in range(N_BOOT)]
    return np.percentile(boot, [2.5, 97.5])


def name(choice):
    return ", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in choice)


table_24b = pd.read_csv(PROJECT / "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv")
scen_24b = list(table_24b["scenario_id"])
true_24b = table_24b.iloc[:, 1:17].to_numpy()
saved = np.load(PROJECT / "outputs/signals_24B/motion_grids.npz")
pool_24b = {k.removeprefix("pixel motion "): v
            for k, v in es.pixel_motion_signals(saved["attempts"], saved["past"], 1.0).items()}
exp_24b = np.array([experiment_of(s) for s in scen_24b])
side_24b = np.array(["center" not in s for s in scen_24b])

scores = pd.read_csv(MAIN / "per_video_scores.csv", index_col=0)
scores = scores[scores.index.str.contains("perspective-center")].dropna()
true_45 = scores.to_numpy()
exp_45 = np.array([experiment_of(s) for s in scores.index])
number_24b = {s[:4]: i for i, s in enumerate(scen_24b)}
past_45 = saved["past"][[number_24b[s[:4]] for s in scores.index]]
grids_45 = np.load(MAIN / "motion_grids_5s.npz")["attempts"][:, :, :24]
pool_45 = {k.removeprefix("pixel motion "): v for k, v in es.pixel_motion_signals(grids_45, past_45, 1.0).items()}

rng = np.random.default_rng(0)
lines = ["Choosing on 4.5B and testing on 24B (the reverse of the frozen judge). 3 signals, gain = pick minus random, "
         "95% CI resampling experiments.", ""]

# 1 and 2: choose on all of 4.5B
choice = choose(pool_45, true_45, np.arange(len(true_45)))
g = gains(choice, pool_24b, true_24b)
lines.append(f"Chosen on all 4.5B videos: {name(choice)}")
lines.append(f"  frozen judge chose:      {name(FROZEN)}")
for label, rows in (("1. all 198 24B scenarios", np.ones(len(g), bool)), ("2. 24B left/right cameras only", side_24b)):
    low, high = interval(g[rows], exp_24b[rows], rng)
    lines.append(f"  {label:34s} {g[rows].mean():+.2f}  [{low:+.2f}, {high:+.2f}]   ({rows.sum()} scenarios x 16)")
f = gains(FROZEN, pool_24b, true_24b)
low, high = interval(f, exp_24b, rng)
lines.append(f"  for reference, frozen judge on 24B (chosen there, in-sample) {f.mean():+.2f}  [{low:+.2f}, {high:+.2f}]")

# 3: halves of the experiments, both directions
rev, fwd, picks = np.zeros(len(true_24b)), np.zeros(len(true_45)), {}
rev_all, fwd_all = [], []
for repeat in range(REPEATS):
    names = np.array(sorted(set(exp_45)))
    half = set(np.random.default_rng(repeat).choice(names, 33, replace=False))
    r, f = np.zeros(len(true_24b)), np.zeros(len(true_45))
    for tuned_on in (True, False):
        tune_45 = np.where([(e in half) == tuned_on for e in exp_45])[0]
        tune_24b = np.where([(e in half) == tuned_on for e in exp_24b])[0]
        test_24b = np.array([(e in half) != tuned_on for e in exp_24b])
        test_45 = np.array([(e in half) != tuned_on for e in exp_45])
        c = choose(pool_45, true_45, tune_45)
        picks[name(c)] = picks.get(name(c), 0) + 1
        r[test_24b] = gains(c, {n: v[test_24b] for n, v in pool_24b.items()}, true_24b[test_24b])
        c = choose(pool_24b, true_24b, tune_24b)
        f[test_45] = gains(c, {n: v[test_45] for n, v in pool_45.items()}, true_45[test_45])
    rev_all.append(r); fwd_all.append(f)
rev, fwd = np.mean(rev_all, 0), np.mean(fwd_all, 0)
lines.append("")
lines.append("3. New model AND new experiments (choose on one half of the experiments, test on the other, 10 halvings both ways)")
for label, values, exp in (("reverse: 4.5B -> 24B", rev, exp_24b), ("forward: 24B -> 4.5B", fwd, exp_45)):
    low, high = interval(values, exp, rng)
    lines.append(f"  {label:34s} {values.mean():+.2f}  [{low:+.2f}, {high:+.2f}]")
lines.append("  signals chosen on 4.5B halves (out of 20 choices):")
for k, v in sorted(picks.items(), key=lambda kv: -kv[1]):
    lines.append(f"    {v:2d}x  {k}")

text = "\n".join(lines) + "\n"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "reverse_check.txt").write_text(text)
print(text)
