"""Choose the judge's signals on MAGI-1 4.5B and test on MAGI-1 24B, the reverse of the frozen judge.
A check from our exploration. Here 24B is the clean test and the 4.5B numbers are in-sample.

    python analysis/tune_on_45b.py

Writes outputs/tune_on_45b/summary.txt and options.csv. Also provides code reused by transfer_between_sizes.py.
"""
from pathlib import Path

import numpy as np

src = Path(__file__).with_name("best_judge.py").read_text()
exec(src.split("options = []")[0].replace("__file__", repr(str(Path(__file__).with_name("best_judge.py")))))

OUT = PROJECT / "outputs/tune_on_45b"
P16 = PROJECT / "outputs/num_candidates/distill_4.5B_16seeds"
s16 = pd.read_csv(P16 / "per_video_scores.csv", index_col=0)
s16.columns = s16.columns.astype(int)
s16 = s16[s16.index.str.contains("perspective-center")].dropna()
scen16, true16 = list(s16.index), s16.to_numpy()
grids16 = (np.load(P16 / "first_second_grids_16seeds.npy") * 255).round().astype(np.uint8)
exp16 = np.array([experiment_of(s) for s in scen16])
tune = {"4.5B seeds 0-15 (16 candidates)": (signals(grids16, past_for(scen16)), true16, exp16)}
halves8 = [(signals(grids16[:, a:b], past_for(scen16)), true16[:, a:b], exp16) for a, b in ((0, 8), (8, 16))]

center24 = np.array(["perspective-center" in s for s in scen_24b])
tests = {"MAGI-1 24B, all 198 views": dev, "MAGI-1 24B, 66 center views": restrict(dev, center24)}
in_sample = {"4.5B seeds 0-7 (in-sample)": halves8[0], "4.5B seeds 8-15 (in-sample)": halves8[1]}
def fit(kind, param, parts):
    return fit_greedy(parts, param) if kind == "greedy" else fit_weighted(parts, param)


frozen_beta = np.array([dict(FROZEN).get(n, 0.0) for n in NAMES], float)


def ci(beta_, data):
    g = judge_gain(beta_, data)
    low, high = interval(g, data[2], np.random.default_rng(0))
    return f"{g.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


options = [(f"greedy {k}", "greedy", k) for k in range(1, 7)] + \
          [(f"weighted lambda {lam:g}", "weighted", lam) for lam in (1e-3, 1e-2, 1e-1, 1.0)]
experiments = np.array(sorted(set(exp16)))
splits = [set(np.random.default_rng(r).choice(experiments, 33, replace=False)) for r in range(REPEATS)]
lines = ["Signals chosen on MAGI-1 4.5B, tested on MAGI-1 24B (24B not used to choose).", ""]
for tune_label, tune_parts in (("16 candidates together", [tune[next(iter(tune))]]), ("two sets of 8 (seeds 0-7, 8-15)", halves8)):
    rows = []
    for label, kind, param in options:
        per_split = []
        for half in splits:
            g = np.zeros(len(exp16))
            for part_in in (half, set(experiments) - half):
                parts = [(*restrict(p, np.isin(p[2], list(part_in)))[:2], 1.0) for p in tune_parts]
                beta, _ = fit(kind, param, parts)
                rows_out = ~np.isin(exp16, list(part_in))
                g[rows_out] = np.mean([judge_gain(beta, restrict(p, rows_out)) for p in tune_parts], 0)
            per_split.append(g)
        held = np.mean(per_split, 0)
        beta, used = fit(kind, param, [(p[0], p[1], 1.0) for p in tune_parts])
        rows.append(dict(tuning=tune_label, option=label, heldout_45b=held.mean(),
                         signals=", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in used) if used else "all 11 weighted",
                         **{n: ci(beta, d) for n, d in {**tests, **in_sample}.items()}))
        print(tune_label, label, f"{held.mean():+.2f}", rows[-1]["MAGI-1 24B, all 198 views"], flush=True)
    t = pd.DataFrame(rows)
    best = t.loc[t.heldout_45b.idxmax()]
    cols = list(tests) + list(in_sample)
    lines += [f"Tuned on 4.5B center, {tune_label}", f"{'option':22s} {'held-out 4.5B':>13s} " + " ".join(f"{c:>28s}" for c in cols)]
    for _, r in t.iterrows():
        lines.append(f"{r.option:22s} {r.heldout_45b:+13.2f} " + " ".join(f"{r[c]:>28s}" for c in cols)
                     + ("  <- picked" if r.option == best.option else ""))
    lines += [f"picked: {best.option}: {best.signals}", ""]
    t.to_csv(OUT / f"options_{'16' if '16' in tune_label else '8x2'}.csv", index=False)
lines.append(f"{'frozen judge (24B)':22s} {'':>13s} " + " ".join(f"{ci(frozen_beta, d):>28s}" for d in {**tests, **in_sample}.values()))
lines.append("Frozen judge: 24B columns in-sample, 4.5B columns clean. Tuned judges: the reverse.")
text = "\n".join(lines) + "\n"
(OUT / "summary.txt").write_text(text)
print(text)
