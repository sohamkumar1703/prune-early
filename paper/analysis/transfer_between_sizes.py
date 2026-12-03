"""Other model families (selection only). Choose the judge's signals on one model and test on another size
of the same family, for Wan 2.2 (5B and A14B) and Cosmos3 (Super and Nano). The test model is never used to choose.

    python analysis/transfer_between_sizes.py --reverse                                                  # tune on A14B, test on 5B
    python analysis/transfer_between_sizes.py --tune "Cosmos3-Super all views" --test "Cosmos3-Nano all views"

Reuses the loading code of tune_on_45b.py, best_judge.py and pooled_check.py.
Writes outputs/other_families/summary_*.txt. Needs the public candidates in data/ (not in this repository).
"""
import sys
from pathlib import Path

src = Path(__file__).with_name("tune_on_45b.py").read_text()
exec(src.split("options = [(f")[0].replace("__file__", repr(str(Path(__file__).with_name("tune_on_45b.py")))))

OUT = PROJECT / "outputs/other_families"
OUT.mkdir(exist_ok=True)
REVERSE = "--reverse" in sys.argv
A, B = ("Wan 2.2 A14B", "Wan 2.2 5B") if REVERSE else ("Wan 2.2 5B", "Wan 2.2 A14B")
if "--tune" in sys.argv:          # any two sets, e.g. --tune Cosmos3-Super --test Cosmos3-Nano
    A, B = sys.argv[sys.argv.index("--tune") + 1], sys.argv[sys.argv.index("--test") + 1]
public = pd.read_csv(PROJECT / "outputs/public_candidates/per_video_scores.csv")
for model in ("super", "nano"):                 # Cosmos3 on all 198 views (pooled_check keeps only the 66 centers)
    order = (PROJECT / f"outputs/public_candidates/judge_scenarios_{model}.txt").read_text().split("\n")
    true = public[public.model == model].pivot(index="scenario_id", columns="run", values="score").loc[order]
    grids = np.load(PROJECT / f"outputs/public_candidates/motion_grids_5s_{model}.npz")["attempts"][:, :, :24]
    other[f"Cosmos3-{model.capitalize()} all views"] = (signals(grids, past_for(order)), true.to_numpy(),
                                                        np.array([experiment_of(s) for s in order]))
train, test = other[A], other[B]
targets = {f"{A} (in-sample)": train, f"{B} (test)": test}
TEST_COL = f"{B} (test)"
SUFFIX = f"_{A}_to_{B}".replace(" ", "_") if "--tune" in sys.argv else ("_reverse" if REVERSE else "")
options = [(f"greedy {k}", "greedy", k) for k in range(1, 7)] + \
          [(f"weighted lambda {lam:g}", "weighted", lam) for lam in (1e-3, 1e-2, 1e-1, 1.0)]
experiments = np.array(sorted(set(train[2])))
splits = [set(np.random.default_rng(r).choice(experiments, len(experiments) // 2, replace=False)) for r in range(REPEATS)]
rows = []
for label, kind, param in options:
    per_split = []
    for half in splits:
        g = np.zeros(len(train[1]))
        for part_in in (half, set(experiments) - half):
            p, t, _ = restrict(train, np.isin(train[2], list(part_in)))
            beta, _ = fit(kind, param, [(p, t, 1.0)])
            out = ~np.isin(train[2], list(part_in))
            g[out] = judge_gain(beta, restrict(train, out))
        per_split.append(g)
    held = np.mean(per_split, 0).mean()
    beta, used = fit(kind, param, [(train[0], train[1], 1.0)])
    rows.append(dict(option=label, heldout_tune=held, **{n: ci(beta, d) for n, d in targets.items()},
                     signals=", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in used) if used else "all 11 weighted"))
    print(label, f"{held:+.2f}", rows[-1][TEST_COL], flush=True)
print(A, train[1].shape, B, test[1].shape)
t = pd.DataFrame(rows)
t.to_csv(OUT / f"options{SUFFIX}.csv", index=False)
best = t.loc[t.heldout_tune.idxmax()]
lines = [f"Signals chosen on {A}, tested on {B} ({B} not used to choose).", "",
         f"{'option':22s} {'held-out tune':>13s} " + " ".join(f"{n:>26s}" for n in targets)]
for _, r in t.iterrows():
    lines.append(f"{r.option:22s} {r.heldout_tune:+13.2f} " + " ".join(f"{r[n]:>26s}" for n in targets)
                 + ("  <- picked" if r.option == best.option else ""))
lines.append(f"{'frozen judge (24B)':22s} {'':>13s} " + " ".join(f"{ci(frozen_beta, d):>26s}" for d in targets.values()))
lines += ["", f"picked: {best.option}: {best.signals}"]
for _, r in t.iterrows():
    lines.append(f"  {r.option:22s} {r.signals}")
text = "\n".join(lines) + "\n"
(OUT / f"summary{SUFFIX}.txt").write_text(text)
print(text)
