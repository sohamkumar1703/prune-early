"""Search over ways of tuning the judge (methods and data) for the best held-out gain on MAGI-1 24B,
then test the winner on MAGI-1 4.5B. A check from our exploration, the frozen judge is not changed.
Its fixed test rule is outputs/best_judge/test_rule.txt. Also provides the loading code that
tune_on_45b.py and transfer_between_sizes.py reuse.

    python analysis/best_judge.py

Writes outputs/best_judge/summary.txt and options.csv. Needs the public candidate sets in data/ (not in this repository).
"""
from itertools import product
from pathlib import Path

import numpy as np

source = (Path(__file__).with_name("pooled_check.py")).read_text()
exec(source.split("# ---- leave one set out")[0].replace("__file__", repr(str(Path(__file__).with_name("pooled_check.py")))))

OUT = PROJECT / "outputs/best_judge"
NAMES = sorted(sets["MAGI-1 24B"][0])
other = {k: v for k, v in sets.items() if not k.startswith("MAGI-1")}
for model, label in (("wan22_5b", "Wan 2.2 5B"), ("wan22_a14b", "Wan 2.2 A14B")):
    cache = PROJECT / f"outputs/wan22/{model}/first_second_grids.npy"
    scores_file = PROJECT / f"outputs/wan22/{model}/per_video_scores.csv"
    if cache.exists() and scores_file.exists():
        sc = pd.read_csv(scores_file, index_col=0).dropna()
        scen = list(sc.index)
        other[label] = (signals(np.load(cache), past_for(scen)), sc.to_numpy(), np.array([experiment_of(s) for s in scen]))
dev = sets["MAGI-1 24B"]


def restrict(data, rows):
    p, t, e = data
    return ({n: v[rows] for n, v in p.items()}, t[rows], e[rows])


def ranks(x):
    r = np.argsort(np.argsort(x, 1), 1).astype(float)
    return r - r.mean(1, keepdims=True)


def agreement(verdict, true):
    r1, r2 = ranks(verdict), ranks(true)
    d = np.sqrt((r1 ** 2).sum(1) * (r2 ** 2).sum(1))
    return np.where(d > 0, (r1 * r2).sum(1) / np.where(d > 0, d, 1), 0).sum()


def fit_greedy(parts, k):
    """parts: [(pool, true, weight)]. Greedy k signals by weighted summed within-scenario rank agreement."""
    verdicts, used = [np.zeros(t.shape) for _, t, _ in parts], []
    for _ in range(k):
        _, n, s = max((sum(w * agreement(v + s * p[n], t) for v, (p, t, w) in zip(verdicts, parts)), n, s)
                      for n in NAMES for s in (1, -1) if n not in [u for u, _ in used])
        verdicts = [v + s * p[n] for v, (p, _, _) in zip(verdicts, parts)]
        used.append((n, s))
    return np.array([dict(used).get(n, 0.0) for n in NAMES], float), used


def fit_weighted(parts, lam):
    xs, ys, ws = [], [], []
    for pool, true, weight in parts:
        f = np.stack([pool[n] for n in NAMES], -1)
        for s in range(len(true)):
            i, j = np.triu_indices(true.shape[1], 1)
            keep = true[s, i] != true[s, j]
            if keep.any():
                xs.append(f[s, i[keep]] - f[s, j[keep]]); ys.append(np.sign(true[s, i[keep]] - true[s, j[keep]]))
                ws.append(np.full(keep.sum(), weight / keep.sum()))
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    w = w / w.sum()
    beta = np.zeros(len(NAMES))
    for _ in range(60):
        p = 1 / (1 + np.exp(np.clip(y * (x @ beta), -50, 50)))
        step = np.linalg.solve((x * (w * p * (1 - p))[:, None]).T @ x + lam * np.eye(len(NAMES)),
                               -(x * (w * y * p)[:, None]).sum(0) + lam * beta)
        beta -= step
        if np.abs(step).max() < 1e-9:
            break
    return beta, None


def judge_gain(beta, data):
    pool, true, _ = data
    v = np.stack([pool[n] for n in NAMES], -1) @ beta
    return true[np.arange(len(true)), v.argmax(1)] - true.mean(1)


options = []
for k, extra in product(range(1, 7), (0.0, 0.5, 1.0)):
    options.append((f"greedy {k}, others x{extra:g}", "greedy", k, extra))
for lam, extra in product((1e-3, 1e-2, 1e-1, 1.0), (0.0, 0.5, 1.0)):
    options.append((f"weighted lambda {lam:g}, others x{extra:g}", "weighted", lam, extra))


def parts_for(experiments_in, extra):
    rows = np.isin(dev[2], list(experiments_in))
    p, t, _ = restrict(dev, rows)
    parts = [(p, t, 1.0)]
    if extra > 0:
        for data in other.values():
            p, t, _ = restrict(data, np.isin(data[2], list(experiments_in)))
            if len(t):
                parts.append((p, t, extra))
    return parts


def fit(kind, param, parts):
    return fit_greedy(parts, param) if kind == "greedy" else fit_weighted(parts, param)


experiments = np.array(sorted(set(dev[2])))
halves = [set(np.random.default_rng(r).choice(experiments, 33, replace=False)) for r in range(REPEATS)]
rows = []
for label, kind, param, extra in options:
    per_repeat = []
    for half in halves:
        g = np.zeros(len(dev[1]))
        for tune in (half, set(experiments) - half):
            beta, _ = fit(kind, param, parts_for(tune, extra))
            test = ~np.isin(dev[2], list(tune))
            g[test] = judge_gain(beta, restrict(dev, test))
        per_repeat.append(g)
    held = np.mean(per_repeat, 0)
    low, high = interval(held, dev[2], np.random.default_rng(0))
    rows.append((label, kind, param, extra, held.mean(), low, high))
    print(f"{label:40s} held-out 24B {held.mean():+.2f} [{low:+.2f}, {high:+.2f}]", flush=True)
table = pd.DataFrame(rows, columns=["option", "kind", "param", "others_weight", "heldout_24b", "low", "high"])
table.sort_values("heldout_24b", ascending=False).to_csv(OUT / "options.csv", index=False)
best = table.loc[table.heldout_24b.idxmax()]
beta, used = fit(best.kind, best.param if best.kind == "weighted" else int(best.param), parts_for(experiments, best.others_weight))

P16 = PROJECT / "outputs/num_candidates/distill_4.5B_16seeds"
s16 = pd.read_csv(P16 / "per_video_scores.csv", index_col=0)
s16.columns = s16.columns.astype(int)
s16 = s16[s16.index.str.contains("perspective-center")].dropna()
scen16, true16 = list(s16.index), s16.to_numpy()
grids16 = (np.load(P16 / "first_second_grids_16seeds.npy") * 255).round().astype(np.uint8)
exp16 = np.array([experiment_of(s) for s in scen16])
tests = {"MAGI-1 24B (in-sample after refit)": dev,
         "MAGI-1 4.5B seeds 0-7 (main test)": (signals(grids16[:, :8], past_for(scen16)), true16[:, :8], exp16),
         "MAGI-1 4.5B seeds 8-15": (signals(grids16[:, 8:], past_for(scen16)), true16[:, 8:], exp16)}
frozen_beta = np.array([dict(FROZEN).get(n, 0.0) for n in NAMES], float)


def ci(beta_, data):
    g = judge_gain(beta_, data)
    low, high = interval(g, data[2], np.random.default_rng(0))
    return f"{g.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


frozen_cv = table[table.option == "greedy 3, others x0"].iloc[0]
lines = ["Best judge by held-out MAGI-1 24B gain (10 halvings of the 66 experiments, both ways).",
         f"Other sets used: {', '.join(other)}", "",
         "Top 10 options by held-out 24B gain:"]
for _, r in table.sort_values("heldout_24b", ascending=False).head(10).iterrows():
    lines.append(f"  {r.option:40s} {r.heldout_24b:+.2f} [{r.low:+.2f}, {r.high:+.2f}]")
lines += [f"  (the frozen judge's recipe, greedy 3 on 24B only: {frozen_cv.heldout_24b:+.2f})", "",
          f"Chosen: {best.option}"]
if used:
    lines.append("  signals: " + ", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in used))
else:
    lines += [f"  {n:22s} {b:+.3f}" for n, b in sorted(zip(NAMES, beta), key=lambda t: -abs(t[1]))]
lines += ["", f"{'test set':38s} {'chosen judge':>24s} {'frozen judge':>24s}"]
for name, data in tests.items():
    lines.append(f"{name:38s} {ci(beta, data):>24s} {ci(frozen_beta, data):>24s}")
text = "\n".join(lines) + "\n"
(OUT / "summary.txt").write_text(text)
print(text)
