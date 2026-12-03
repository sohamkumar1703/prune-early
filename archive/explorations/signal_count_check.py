"""
How many signals should the judge add? A check on the choice of 3, not a new judge (the frozen judge is not changed).

Same recipe as analysis/held_out_check.py: greedy choice on 24B for half of the experiments, tested on the other half,
10 halvings both ways. Done for 1 to 8 signals from the 11 pixel-motion signals. Test sets (other half only):
  MAGI-1 24B        the other half of the 24B experiments (16 candidates each)
  MAGI-1 4.5B       our 66 center scenarios x 8 seeds
  Kandinsky-WM      leaderboard videos, 198 scenarios x 4 runs (outputs/public_sets)
  Cosmos3-Nano LB   leaderboard videos, standard prompts, 198 x 4 (outputs/public_sets)
  Cosmos3-Super/Nano our step 4b runs, 66 center x 4 (outputs/public_candidates)
Gain = the judge's single pick minus a random pick, as in held_out_check.py.

    python archive/explorations/signal_count_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "external" / "GeoPhys"), str(PROJECT)]
from prune_early import early_signals as es

MAIN = PROJECT / "outputs/magi_4.5B/distill_4.5B_main"
OUT = PROJECT / "outputs/pooled_check"
COUNTS, REPEATS, N_BOOT = range(1, 9), 10, 10000


def experiment_of(scenario):
    return scenario.split("_", 2)[2].removesuffix(".mp4")


def agreement(verdict, true, rows):
    r1 = np.argsort(np.argsort(verdict[rows], 1), 1).astype(float)
    r2 = np.argsort(np.argsort(true[rows], 1), 1).astype(float)
    r1 -= r1.mean(1, keepdims=True); r2 -= r2.mean(1, keepdims=True)
    return np.mean((r1 * r2).sum(1) / np.sqrt((r1 ** 2).sum(1) * (r2 ** 2).sum(1)))


def choose(pool, true, tune, how_many):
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


table_24b = pd.read_csv(PROJECT / "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv")
scenarios_24b = list(table_24b["scenario_id"])
true_24b = table_24b.iloc[:, 1:17].to_numpy()
saved = np.load(PROJECT / "outputs/signals_24B/motion_grids.npz")
past_24b = saved["past"]
pool_24b = {k.removeprefix("pixel motion "): v
            for k, v in es.pixel_motion_signals(saved["attempts"], past_24b, 1.0).items()}
exp_24b = np.array([experiment_of(s) for s in scenarios_24b])

scores = pd.read_csv(MAIN / "per_video_scores.csv", index_col=0)
scores = scores[scores.index.str.contains("perspective-center")].dropna()
true_45 = scores.to_numpy()
exp_45 = np.array([experiment_of(s) for s in scores.index])
grids_45 = np.load(MAIN / "motion_grids_5s.npz")["attempts"][:, :, :24]
number_24b = {s[:4]: i for i, s in enumerate(scenarios_24b)}
past_45 = past_24b[[number_24b[s[:4]] for s in scores.index]]
pool_45 = {k.removeprefix("pixel motion "): v for k, v in es.pixel_motion_signals(grids_45, past_45, 1.0).items()}

tests = {"MAGI-1 24B": (pool_24b, true_24b, exp_24b), "MAGI-1 4.5B": (pool_45, true_45, exp_45)}
lb = pd.read_csv(PROJECT / "outputs/public_sets/per_video_scores.csv")
for name, label in (("kandinsky", "Kandinsky-WM"), ("cosmos3nano_plain", "Cosmos3-Nano LB")):
    part = lb[lb.set == name]
    scen = sorted(part.scenario_id.unique())     # same order as the cached grids (archive/explorations/peek_ceiling.py)
    true = part.pivot(index="scenario_id", columns="run", values="score").loc[scen].to_numpy()
    grids = np.load(PROJECT / f"outputs/public_sets/grids_{name}.npz")["attempts"][:, :, :24]
    past = past_24b[[number_24b[s[:4]] for s in scen]]
    pool = {k.removeprefix("pixel motion "): v for k, v in es.pixel_motion_signals(grids, past, 1.0).items()}
    tests[label] = (pool, true, np.array([experiment_of(s) for s in scen]))
step4b = pd.read_csv(PROJECT / "outputs/public_candidates/per_video_scores.csv")
for model in ("super", "nano"):
    order = (PROJECT / f"outputs/public_candidates/judge_scenarios_{model}.txt").read_text().split("\n")
    scen = list(scores.index)
    grids = np.load(PROJECT / f"outputs/public_candidates/motion_grids_5s_{model}.npz")["attempts"][[order.index(s) for s in scen]][:, :, :24]
    true = step4b[step4b.model == model].pivot(index="scenario_id", columns="run", values="score").loc[scen].to_numpy()
    pool = {k.removeprefix("pixel motion "): v for k, v in es.pixel_motion_signals(grids, past_45, 1.0).items()}
    tests[f"Cosmos3-{model.capitalize()}"] = (pool, true, exp_45)

FROZEN = [("consensus_overlap", 1), ("area", 1), ("consensus_corr", 1)]
for label, (pool, true, _) in tests.items():
    print(f"frozen judge on {label} (not held out): {gains(FROZEN, pool, true).mean():+.2f}", flush=True)

per = {(k, label): [] for k in COUNTS for label in tests}
for repeat in range(REPEATS):
    names = np.array(sorted(set(exp_45)))
    half = set(np.random.default_rng(repeat).choice(names, 33, replace=False))
    g = {(k, label): np.zeros(len(t[1])) for k in COUNTS for label, t in tests.items()}
    for tuned_on in (True, False):
        tune = np.where([(e in half) == tuned_on for e in exp_24b])[0]
        choice = choose(pool_24b, true_24b, tune, max(COUNTS))       # greedy, so the first k are the k-signal choice
        for label, (pool, true, exp) in tests.items():
            test = np.array([(e in half) != tuned_on for e in exp])
            for k in COUNTS:
                g[(k, label)][test] = gains(choice[:k], {n: v[test] for n, v in pool.items()}, true[test])
    for key in per:
        per[key].append(g[key])
    print(f"repeat {repeat}: 4.5B " + "  ".join(f"{k}:{g[(k, 'MAGI-1 4.5B')].mean():+.2f}" for k in COUNTS), flush=True)

rng = np.random.default_rng(0)
lines = ["held-out gain (judge pick minus random pick), 10 halvings both ways, 95% CI resampling experiments"]
for label, (pool, true, exp) in tests.items():
    lines.append(f"\n{label} ({true.shape[0]} scenarios x {true.shape[1]} candidates), frozen judge not held out: "
                 f"{gains(FROZEN, pool, true).mean():+.2f}")
    groups = [np.where(exp == e)[0] for e in sorted(set(exp))]
    for k in COUNTS:
        x = np.mean(per[(k, label)], 0)
        boot = [x[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].mean()
                for _ in range(N_BOOT)]
        low, high = np.percentile(boot, [2.5, 97.5])
        lines.append(f"  {k} signals  {x.mean():+.2f}  [{low:+.2f}, {high:+.2f}]")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "signal_count.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
