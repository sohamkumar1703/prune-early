"""A non-greedy judge: learn a weight for each of the 11 rescaled first-second signals from within-scenario pairs on
non-MAGI-1 videos, then test on MAGI-1. A check; the frozen judge is unchanged.

Model: pairwise logistic regression. For every pair of candidates in a scenario with different true scores, the
difference of their 11 rescaled signals predicts which scored higher; every scenario gets the same total weight.
L2 penalty lambda, chosen without MAGI-1: leave one of the 5 non-MAGI-1 sets out, fit on the other four, measure the
judge's gain on the one left out, average over the five; the lambda with the best average is refit on all five.
Tuning sets and signals: analysis/pooled_check.py (Kandinsky-WM, Cosmos3-Nano LB, Cosmos3-Super, Cosmos3-Nano, SkyReels-V2).
Tests: MAGI-1 24B (all 198, center 66), 4.5B seeds 0-7, seeds 8-15. Gain = pick minus random, 95% CI.

    python archive/explorations/weighted_judge.py                   # all 5 sets
    python archive/explorations/weighted_judge.py --cosmos3-super   # Cosmos3-Super alone
"""
from pathlib import Path

import numpy as np

source = (Path(__file__).resolve().parents[2].joinpath("analysis", "pooled_check.py")).read_text()
exec(source.split("# ---- leave one set out")[0].replace("__file__", repr(str(Path(__file__).resolve().parents[2].joinpath("analysis", "pooled_check.py")))))

others = [k for k in sets if not k.startswith("MAGI-1")]
NAMES = sorted(sets["MAGI-1 24B"][0])
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def features(pool):
    return np.stack([pool[n] for n in NAMES], -1)                       # [scenarios, candidates, 11]


def pairs(set_names):
    """Signal differences, labels (+1 / -1) and weights (each scenario sums to 1) over the given sets."""
    xs, ys, ws = [], [], []
    for name in set_names:
        pool, true, _ = sets[name]
        f = features(pool)
        for s in range(len(true)):
            i, j = np.triu_indices(true.shape[1], 1)
            keep = true[s, i] != true[s, j]
            if keep.sum() == 0:
                continue
            i, j = i[keep], j[keep]
            xs.append(f[s, i] - f[s, j]); ys.append(np.sign(true[s, i] - true[s, j]))
            ws.append(np.full(len(i), 1.0 / len(i)))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)


def fit(set_names, lam):
    """Weighted L2 logistic regression without intercept, by Newton's method."""
    x, y, w = pairs(set_names)
    w = w / w.sum()
    beta = np.zeros(x.shape[1])
    for _ in range(50):
        m = y * (x @ beta)
        p = 1 / (1 + np.exp(m))                                         # d loss / d margin = -p
        grad = -(x * (w * y * p)[:, None]).sum(0) + lam * beta
        hess = (x * (w * p * (1 - p))[:, None]).T @ x + lam * np.eye(len(beta))
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def judge_gains(beta, pool, true):
    verdict = features(pool) @ beta
    return true[np.arange(len(true)), verdict.argmax(1)] - true.mean(1)


import sys                                                                  # noqa: E402
TUNING = ["Cosmos3-Super"] if "--cosmos3-super" in sys.argv else others


def split_set(name, rows):
    pool, true, exp = sets[name]
    return ({n: v[rows] for n, v in pool.items()}, true[rows], exp[rows])


validation = {}
for lam in LAMBDAS:
    if len(TUNING) > 1:                     # leave one non-MAGI-1 set out
        validation[lam] = np.mean([judge_gains(fit([k for k in TUNING if k != held], lam), *sets[held][:2]).mean()
                                   for held in TUNING])
    else:                                   # one set: halves of its experiments, 10 times
        name, scores_ = TUNING[0], []
        exps = np.array(sorted(set(sets[name][2])))
        for r in range(REPEATS):
            half = set(np.random.default_rng(r).choice(exps, len(exps) // 2, replace=False))
            a_rows = np.array([x in half for x in sets[name][2]])
            for tune_rows in (a_rows, ~a_rows):
                sets["_tune"], sets["_test"] = split_set(name, tune_rows), split_set(name, ~tune_rows)
                scores_.append(judge_gains(fit(["_tune"], lam), *sets["_test"][:2]).mean())
        sets.pop("_tune"), sets.pop("_test")
        validation[lam] = np.mean(scores_)
best = max(validation, key=validation.get)
beta = fit(TUNING, best)

# MAGI-1 test sets
P16 = PROJECT / "outputs/num_candidates/distill_4.5B_16seeds"
s16 = pd.read_csv(P16 / "per_video_scores.csv", index_col=0)
s16.columns = s16.columns.astype(int)
s16 = s16[s16.index.str.contains("perspective-center")].dropna()
scen16, true16 = list(s16.index), s16.to_numpy()
grids16 = (np.load(P16 / "first_second_grids_16seeds.npy") * 255).round().astype(np.uint8)
exp16 = np.array([experiment_of(s) for s in scen16])
p24, t24, e24 = sets["MAGI-1 24B"]
center = np.array(["perspective-center" in x for x in scen_24b])
tests = {"24B all": (p24, t24, e24),
         "24B center": ({n: v[center] for n, v in p24.items()}, t24[center], e24[center]),
         "4.5B seeds 0-7": (signals(grids16[:, :8], past_for(scen16)), true16[:, :8], exp16),
         "4.5B seeds 8-15": (signals(grids16[:, 8:], past_for(scen16)), true16[:, 8:], exp16)}


def ci(g, exp):
    low, high = interval(g, exp, np.random.default_rng(0))
    return f"{g.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


lines = [f"Weighted judge: all 11 signals, weights from pairwise logistic regression on {', '.join(TUNING)}.",
         "Validation (non-MAGI-1 only), mean gain by penalty: "
         + "  ".join(f"{lam:g}: {v:+.3f}" for lam, v in validation.items()) + f"   -> lambda = {best:g}", "",
         "Weights (on rescaled signals, higher verdict is better):"]
lines += [f"  {n:22s} {b:+.3f}" for n, b in sorted(zip(NAMES, beta), key=lambda t: -abs(t[1]))]
lines += ["", f"{'test set':18s} {'weighted judge':>24s} {'frozen judge':>24s}"]
for name, (pool, true, exp) in tests.items():
    lines.append(f"{name:18s} {ci(judge_gains(beta, pool, true), exp):>24s} {ci(gains(FROZEN, pool, true), exp):>24s}")
text = "\n".join(lines) + "\n"
(PROJECT / ("outputs/pooled_check/weighted_judge_cosmos3_super.txt" if len(TUNING) == 1 else "outputs/pooled_check/weighted_judge.txt")).write_text(text)
print(text)
