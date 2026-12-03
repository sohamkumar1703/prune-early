"""Tune the judge on mixed-model candidate pools: for each Physics-IQ Verified center scenario, the 4 videos of each of
5 non-MAGI-1 models (Kandinsky-WM, Cosmos3-Nano LB, Cosmos3-Super, Cosmos3-Nano, SkyReels-V2) are 20 candidates of one
scenario. Signals (including consensus) are computed over all 20. Test on MAGI-1 24B and 4.5B. A check; the frozen
judge is unchanged.

Two versions: as is, and with each model's average removed from every rescaled signal (so the judge cannot just learn
"which model is better" and must learn what separates attempts). Choice: the greedy 3 signals, and the weighted
11-signal judge of archive/explorations/weighted_judge.py (penalty chosen on halves of the 66 experiments, no MAGI-1).
Gain = pick minus random pick, 95% CI resampling experiments.

    python archive/explorations/mixed_models_tuning.py
"""
from pathlib import Path

import numpy as np

source = (Path(__file__).resolve().parents[2].joinpath("analysis", "pooled_check.py")).read_text()
exec(source.split("# ---- leave one set out")[0].replace("__file__", repr(str(Path(__file__).resolve().parents[2].joinpath("analysis", "pooled_check.py")))))

# ---- the mixed pool: 66 center scenarios x 20 candidates
lb = pd.read_csv(PROJECT / "outputs/public_sets/per_video_scores.csv")
blocks, scores, models = [], [], []
for key, label in (("kandinsky", "Kandinsky-WM"), ("cosmos3nano_plain", "Cosmos3-Nano LB")):
    part = lb[lb.set == key]
    scen = sorted(part.scenario_id.unique())
    g = np.load(PROJECT / f"outputs/public_sets/grids_{key}.npz")["attempts"][:, :, :24]
    blocks.append(g[[scen.index(s) for s in center]])
    scores.append(part.pivot(index="scenario_id", columns="run", values="score").loc[center].to_numpy())
    models += [label] * g.shape[1]
for model in ("super", "nano"):
    order = (PROJECT / f"outputs/public_candidates/judge_scenarios_{model}.txt").read_text().split("\n")
    g = np.load(PROJECT / f"outputs/public_candidates/motion_grids_5s_{model}.npz")["attempts"][[order.index(s) for s in center]][:, :, :24]
    blocks.append(g)
    scores.append(step4b[step4b.model == model].pivot(index="scenario_id", columns="run", values="score").loc[center].to_numpy())
    models += [f"Cosmos3-{model.capitalize()}"] * g.shape[1]
g = np.load(sky / "motion_grids_5s.npz")["attempts"][:, :, :24]
blocks.append(g)
scores.append(pd.read_csv(sky / "per_video_scores.csv", index_col=0).loc[center].to_numpy())
models += ["SkyReels-V2"] * g.shape[1]
grids_mix, true_mix, models = np.concatenate(blocks, 1), np.concatenate(scores, 1), np.array(models)
assert grids_mix.shape[:2] == true_mix.shape == (66, len(models)), (grids_mix.shape, true_mix.shape)
pool_mix = signals(grids_mix, past_for(center))
exp_mix = np.array([experiment_of(s) for s in center])
centered = {n: v - np.array([v[:, models == m].mean() if (models == m).any() else 0 for m in models])[None, :]
            for n, v in pool_mix.items()}

# ---- MAGI-1 tests
P16 = PROJECT / "outputs/num_candidates/distill_4.5B_16seeds"
s16 = pd.read_csv(P16 / "per_video_scores.csv", index_col=0)
s16.columns = s16.columns.astype(int)
s16 = s16[s16.index.str.contains("perspective-center")].dropna()
scen16, true16 = list(s16.index), s16.to_numpy()
grids16 = (np.load(P16 / "first_second_grids_16seeds.npy") * 255).round().astype(np.uint8)
exp16 = np.array([experiment_of(s) for s in scen16])
p24, t24, e24 = sets["MAGI-1 24B"]
c24 = np.array(["perspective-center" in x for x in scen_24b])
tests = {"24B all": (p24, t24, e24),
         "24B center": ({n: v[c24] for n, v in p24.items()}, t24[c24], e24[c24]),
         "4.5B seeds 0-7": (signals(grids16[:, :8], past_for(scen16)), true16[:, :8], exp16),
         "4.5B seeds 8-15": (signals(grids16[:, 8:], past_for(scen16)), true16[:, 8:], exp16)}
NAMES = sorted(p24)


def weights(pool, true, lam):
    f = np.stack([pool[n] for n in NAMES], -1)
    xs, ys, ws = [], [], []
    for s in range(len(true)):
        i, j = np.triu_indices(true.shape[1], 1)
        keep = true[s, i] != true[s, j]
        xs.append(f[s, i[keep]] - f[s, j[keep]]); ys.append(np.sign(true[s, i[keep]] - true[s, j[keep]]))
        ws.append(np.full(keep.sum(), 1.0 / max(keep.sum(), 1)))
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    w = w / w.sum()
    beta = np.zeros(len(NAMES))
    for _ in range(50):
        p = 1 / (1 + np.exp(y * (x @ beta)))
        step = np.linalg.solve((x * (w * p * (1 - p))[:, None]).T @ x + lam * np.eye(len(NAMES)),
                               -(x * (w * y * p)[:, None]).sum(0) + lam * beta)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def weighted_gain(beta, pool, true):
    v = np.stack([pool[n] for n in NAMES], -1) @ beta
    return true[np.arange(len(true)), v.argmax(1)] - true.mean(1)


def pick_lambda(pool, true, exp):
    exps, best = np.array(sorted(set(exp))), {}
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        vals = []
        for r in range(REPEATS):
            half = np.array([x in set(np.random.default_rng(r).choice(exps, 33, replace=False)) for x in exp])
            for a in (half, ~half):
                vals.append(weighted_gain(weights({n: v[a] for n, v in pool.items()}, true[a], lam),
                                          {n: v[~a] for n, v in pool.items()}, true[~a]).mean())
        best[lam] = np.mean(vals)
    return max(best, key=best.get)


def ci(g, exp):
    low, high = interval(g, exp, np.random.default_rng(0))
    return f"{g.mean():+.2f} [{low:+.2f},{high:+.2f}]"


fmt = lambda c: ", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in c)      # noqa: E731
lines = ["Tuned on mixed-model pools: 66 Physics-IQ Verified center scenarios x 20 candidates "
         "(4 each from Kandinsky-WM, Cosmos3-Nano LB, Cosmos3-Super, Cosmos3-Nano, SkyReels-V2). Tested on MAGI-1.", "",
         f"{'judge':44s}" + "".join(f"{t:>22s}" for t in tests)]
for label, pool in (("as is", pool_mix), ("model average removed", centered)):
    choice = choose([(pool, true_mix)])
    lam = pick_lambda(pool, true_mix, exp_mix)
    beta = weights(pool, true_mix, lam)
    lines.append(f"{'greedy 3, ' + label:44s}" + "".join(f"{ci(gains(choice, *t[:2]), t[2]):>22s}" for t in tests.values()))
    lines.append(f"{'   chose: ' + fmt(choice):44s}")
    lines.append(f"{'weighted 11 (lambda ' + format(lam, 'g') + '), ' + label:44s}"
                 + "".join(f"{ci(weighted_gain(beta, *t[:2]), t[2]):>22s}" for t in tests.values()))
lines.append(f"{'frozen judge (24B)':44s}" + "".join(f"{ci(gains(FROZEN, *t[:2]), t[2]):>22s}" for t in tests.values()))
text = "\n".join(lines) + "\n"
(PROJECT / "outputs/pooled_check/mixed_models_tuning.txt").write_text(text)
print(text)
