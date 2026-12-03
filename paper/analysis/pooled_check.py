"""Tune the judge on several video models together and test on one left out. A check from our exploration,
the frozen judge is not changed.

For each candidate set in turn, tune on all the other sets using half of the experiments, and test on the left-out
set using the other half, over 10 random halvings. Compared with the frozen judge and with a judge tuned on
MAGI-1 24B only. Also provides the loading code that wan_tuning.py and best_judge.py reuse.

    python analysis/pooled_check.py

Writes outputs/pooled_check/pooled_check.txt. Needs the public candidate sets in data/ (not in this repository).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT.parent / "external" / "GeoPhys"), str(PROJECT)]
from prune_early import early_signals as es          # noqa: E402

MAIN = PROJECT / "outputs/magi_4.5B/distill_4.5B_main"
K, REPEATS, N_BOOT = 3, 10, 10000
FROZEN = [("consensus_overlap", 1), ("area", 1), ("consensus_corr", 1)]


def experiment_of(scenario):
    return scenario.split("_", 2)[2].removesuffix(".mp4")


def ranks(x):
    r = np.argsort(np.argsort(x, 1), 1).astype(float)
    return r - r.mean(1, keepdims=True)


def agreement_sum(verdict, true):
    """sum over scenarios of the within-scenario rank correlation (so sets can be pooled)"""
    r1, r2 = ranks(verdict), ranks(true)
    d = np.sqrt((r1 ** 2).sum(1) * (r2 ** 2).sum(1))
    return np.where(d > 0, (r1 * r2).sum(1) / np.where(d > 0, d, 1), 0).sum()


def choose(parts):
    """parts: list of (pool, true) restricted to the tuning rows. Greedy 3 signals with signs."""
    names = list(parts[0][0])
    verdicts, used = [np.zeros(t.shape) for _, t in parts], []
    for _ in range(K):
        best = max((sum(agreement_sum(v + s * p[n], t) for v, (p, t) in zip(verdicts, parts)), n, s)
                   for n in names for s in (1, -1) if n not in [u for u, _ in used])
        _, n, s = best
        verdicts = [v + s * p[n] for v, (p, _) in zip(verdicts, parts)]
        used.append((n, s))
    return used


def gains(choice, pool, true):
    verdict = sum(sign * pool[name] for name, sign in choice)
    return true[np.arange(len(true)), verdict.argmax(1)] - true.mean(1)


def interval(values, experiments, rng):
    groups = [np.where(experiments == e)[0] for e in sorted(set(experiments))]
    boot = [values[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].mean()
            for _ in range(N_BOOT)]
    return np.percentile(boot, [2.5, 97.5])


def signals(grids, past):
    return {k.removeprefix("pixel motion "): v for k, v in es.pixel_motion_signals(grids, past, 1.0).items()}


# ---- the seven sets: name -> (signal pool, true scores, experiment of each scenario)
table_24b = pd.read_csv(PROJECT.parent / "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv")
scen_24b = list(table_24b["scenario_id"])
saved = np.load(PROJECT / "outputs/signals_24B/motion_grids.npz")
number_24b = {s[:4]: i for i, s in enumerate(scen_24b)}


def past_for(scen):
    return saved["past"][[number_24b[s[:4]] for s in scen]]


sets = {"MAGI-1 24B": (signals(saved["attempts"], saved["past"]), table_24b.iloc[:, 1:17].to_numpy(), scen_24b)}
main = pd.read_csv(MAIN / "per_video_scores.csv", index_col=0)
main = main[main.index.str.contains("perspective-center")].dropna()
center = list(main.index)
sets["MAGI-1 4.5B"] = (signals(np.load(MAIN / "motion_grids_5s.npz")["attempts"][:, :, :24], past_for(center)),
                       main.to_numpy(), center)
lb = pd.read_csv(PROJECT / "outputs/public_sets/per_video_scores.csv")
for key, label in (("kandinsky", "Kandinsky-WM"), ("cosmos3nano_plain", "Cosmos3-Nano LB")):
    part = lb[lb.set == key]
    scen = sorted(part.scenario_id.unique())
    sets[label] = (signals(np.load(PROJECT / f"outputs/public_sets/grids_{key}.npz")["attempts"][:, :, :24], past_for(scen)),
                   part.pivot(index="scenario_id", columns="run", values="score").loc[scen].to_numpy(), scen)
public = pd.read_csv(PROJECT / "outputs/public_candidates/per_video_scores.csv")
for model in ("super", "nano"):
    order = (PROJECT / f"outputs/public_candidates/judge_scenarios_{model}.txt").read_text().split("\n")
    grids = np.load(PROJECT / f"outputs/public_candidates/motion_grids_5s_{model}.npz")["attempts"][[order.index(s) for s in center]]
    true = public[public.model == model].pivot(index="scenario_id", columns="run", values="score").loc[center]
    sets[f"Cosmos3-{model.capitalize()}"] = (signals(grids[:, :, :24], past_for(center)), true.to_numpy(), center)
sky = PROJECT / "outputs/skyreels/skyreels_4cand"
sets["SkyReels-V2 1.3B"] = (signals(np.load(sky / "motion_grids_5s.npz")["attempts"][:, :, :24], past_for(center)),
                            pd.read_csv(sky / "per_video_scores.csv", index_col=0).loc[center].to_numpy(), center)
sets = {k: (pool, true, np.array([experiment_of(s) for s in scen])) for k, (pool, true, scen) in sets.items()}

# ---- leave one set out, tune on the rest (one half of the experiments), test on it (other half)
experiments = np.array(sorted(set(sets["MAGI-1 4.5B"][2])))
rng = np.random.default_rng(0)
lines = ["Tune on all other video models, test on the one left out, on experiments not used for tuning "
         "(10 halvings both ways). 3 signals, gain = pick minus random, 95% CI resampling experiments.", "",
         f"{'left out':18s} {'frozen judge':>22s} {'tuned on 24B only':>24s} {'tuned on all others':>24s}"]
chosen_log = {}
for held, (pool, true, exp) in sets.items():
    pooled, only24 = [], []
    for repeat in range(REPEATS):
        half = set(np.random.default_rng(repeat).choice(experiments, 33, replace=False))
        a, b = np.zeros(len(true)), np.zeros(len(true))
        for tuned_on in (True, False):
            parts = []
            for name, (p, t, e) in sets.items():
                if name == held:
                    continue
                rows = np.array([(x in half) == tuned_on for x in e])
                parts.append(({n: v[rows] for n, v in p.items()}, t[rows]))
            test = np.array([(x in half) != tuned_on for x in exp])
            sub = {n: v[test] for n, v in pool.items()}
            c = choose(parts)
            chosen_log.setdefault(held, []).append(", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in c))
            a[test] = gains(c, sub, true[test])
            if held != "MAGI-1 24B":
                p24, t24, e24 = sets["MAGI-1 24B"]
                rows = np.array([(x in half) == tuned_on for x in e24])
                b[test] = gains(choose([({n: v[rows] for n, v in p24.items()}, t24[rows])]), sub, true[test])
        pooled.append(a); only24.append(b)
    cells = []
    for values in (gains(FROZEN, pool, true), np.mean(only24, 0), np.mean(pooled, 0)):
        low, high = interval(values, exp, rng)
        cells.append(f"{values.mean():+.2f} [{low:+.2f}, {high:+.2f}]")
    if held == "MAGI-1 24B":
        cells[0] += "*"; cells[1] = "(is the tuning set)"
    lines.append(f"{held:18s} {cells[0]:>22s} {cells[1]:>24s} {cells[2]:>24s}")
    print(lines[-1], flush=True)

lines += ["", "* frozen judge on 24B is in-sample (chosen there).",
          "Frozen judge = chosen once on all of 24B, so on the other sets the experiments were seen at tuning time.", "",
          "Most common choice when tuning on all others:"]
for held, picks in chosen_log.items():
    top = pd.Series(picks).value_counts()
    lines.append(f"  without {held:18s} {top.iloc[0]:2d}/20  {top.index[0]}")
text = "\n".join(lines) + "\n"
(PROJECT / "outputs/pooled_check/pooled_check.txt").write_text(text)
print(text)
