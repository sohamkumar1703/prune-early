"""Held-out version of the main result: no experiment is scored by a judge that saw its true scores.

The frozen judge was chosen on all 198 MAGI-1 24B scenarios, which include the 66 test experiments. Here each half
of the experiments chooses its own 3 signals on 24B with the same recipe, and is tested on the other half of the
4.5B videos.

    python analysis/held_out_check.py

Writes outputs/magi_4.5B/distill_4.5B_main/held_out_summary.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT.parent / "external" / "GeoPhys"), str(PROJECT)]
from prune_early import early_signals as es

MAIN = PROJECT / "outputs/magi_4.5B/distill_4.5B_main"
VIDEOS = PROJECT / "data/videos/distill_4.5B"
FROZEN = ["consensus_overlap", "area", "consensus_corr"]
REPEATS, N_BOOT = 10, 10000


def experiment_of(scenario):
    return scenario.split("_", 2)[2].removesuffix(".mp4")


def agreement(verdict, true, rows):
    r1 = np.argsort(np.argsort(verdict[rows], 1), 1).astype(float)      # high verdict = good
    r2 = np.argsort(np.argsort(true[rows], 1), 1).astype(float)
    r1 -= r1.mean(1, keepdims=True); r2 -= r2.mean(1, keepdims=True)
    return np.mean((r1 * r2).sum(1) / np.sqrt((r1 ** 2).sum(1) * (r2 ** 2).sum(1)))


def choose(pool, true, tune, how_many=3):
    """Greedy on the tuning rows only. Returns [(signal, sign)], sign +1 = prefer higher."""
    verdict, used = np.zeros(true.shape), []
    for _ in range(how_many):
        _, name, sign = max((agreement(verdict + s * table, true, tune), n, s)
                            for n, table in pool.items() for s in (1, -1)
                            if n not in [u for u, _ in used])
        verdict = verdict + sign * pool[name]
        used.append((name, sign))
    return used


def gains(choice, pool, true):
    """Pick minus random for every test scenario."""
    verdict = sum(sign * pool[name] for name, sign in choice)
    return true[np.arange(len(true)), verdict.argmax(1)] - true.mean(1)


# 24B: the tuning data, as in notebooks 03b and 04
table_24b = pd.read_csv(PROJECT.parent / "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv")
scenarios_24b = list(table_24b["scenario_id"])
true_24b = table_24b.iloc[:, 1:17].to_numpy()
saved = np.load(PROJECT / "outputs/signals_24B/motion_grids.npz")
past_24b = saved["past"]
pool_24b = {k.removeprefix("pixel motion "): v
            for k, v in es.pixel_motion_signals(saved["attempts"], past_24b, 1.0).items()}
exp_24b = np.array([experiment_of(s) for s in scenarios_24b])

full_choice = choose(pool_24b, true_24b, np.arange(198))
print("chosen on all 198:", full_choice)
assert sorted(n for n, _ in full_choice) == sorted(FROZEN), "does not reproduce the frozen choice"

# 4.5B: the 66 center scenarios with all 8 seeds
scores = pd.read_csv(MAIN / "per_video_scores.csv", index_col=0)
scores = scores[scores.index.str.contains("perspective-center")].dropna()
assert scores.shape == (66, 8), scores.shape
true_45 = scores.to_numpy()
exp_45 = np.array([experiment_of(s) for s in scores.index])
paths = []
for scenario in scores.index:
    for seed in range(8):
        paths.append(next(VIDEOS.glob(f"gpu*/120f/{scenario}/candidate_{seed:03d}.mp4")))
grids = Parallel(n_jobs=4, batch_size=8)(delayed(es.motion_grid)(p, 24) for p in paths)
attempts = np.stack(grids).reshape(66, 8, 24, es.GRID_H, es.GRID_W)
attempts = (attempts * 255).round().astype(np.uint8)
number_24b = {s[:4]: i for i, s in enumerate(scenarios_24b)}
past_45 = past_24b[[number_24b[s[:4]] for s in scores.index]]     # same conditioning video
pool_45 = {k.removeprefix("pixel motion "): v
           for k, v in es.pixel_motion_signals(attempts, past_45, 1.0).items()}

# Check against the real frozen run before trusting anything below
frozen = gains([(n, 1) for n in FROZEN], pool_45, true_45)
print(f"frozen, this code: {frozen.mean():+.2f}  (evaluate_candidates: see summary.txt)")

# Half/half, both ways, 10 repeats: every experiment is tested only by judges that never saw it
per_repeat, rows = [], []
for repeat in range(REPEATS):
    names = np.array(sorted(set(exp_45)))
    half = set(np.random.default_rng(repeat).choice(names, 33, replace=False))
    gain = np.zeros(66)
    for tuned_on in (True, False):
        tune = np.where([(e in half) == tuned_on for e in exp_24b])[0]
        test = np.array([(e in half) != tuned_on for e in exp_45])
        choice = choose(pool_24b, true_24b, tune)
        gain[test] = gains(choice, {k: v[test] for k, v in pool_45.items()}, true_45[test])
        rows.append({"repeat": repeat, "tuned_on_half_a": tuned_on, "signals": str(choice), "gain": gain[test].mean(),
                     "frozen_same_scenarios": frozen[test].mean()})
    per_repeat.append(gain)
    print(f"repeat {repeat}: held out {gain.mean():+.2f}", flush=True)

result = np.mean(per_repeat, axis=0)
rng = np.random.default_rng(0)
boot = [result[rng.integers(0, 66, 66)].mean() for _ in range(N_BOOT)]
low, high = np.percentile(boot, [2.5, 97.5])
splits = pd.DataFrame(rows)
splits.to_csv(MAIN / "held_out_splits.csv", index=False)
text = (f"held-out judge gain   {result.mean():+.2f}   95% CI [{low:+.2f}, {high:+.2f}], 66 experiments\n"
        f"frozen judge gain     {frozen.mean():+.2f}\n"
        f"repeats, lowest/highest {min(g.mean() for g in per_repeat):+.2f} / {max(g.mean() for g in per_repeat):+.2f}\n"
        f"halves above zero     {(splits.gain > 0).sum()} of {len(splits)}\n"
        f"signal use\n{pd.Series([n for c in splits.signals for n in eval(c)]).value_counts().to_string()}\n")
(MAIN / "held_out_summary.txt").write_text(text)
print(text)
