"""Which non-MAGI-1 tuning sets, alone or together, give a judge that does well on MAGI-1 4.5B? A check.

The 5 non-MAGI-1 sets of analysis/pooled_check.py (Kandinsky-WM, Cosmos3-Nano LB, Cosmos3-Super, Cosmos3-Nano, SkyReels-V2),
every one of the 31 combinations. Same greedy 3-signal recipe and pool, whose loading code this reuses.
  A. chosen on all experiments of the combination, tested on all 66 4.5B scenarios
  B. chosen on half of the experiments, tested on the other half, 10 halvings both ways
Picking the best combination by its 4.5B gain would be tuning on the test set, so all 31 are listed and none is
singled out as "the" result. Gain = pick minus random pick on 4.5B seeds 0-7, 95% CI resampling experiments.

    python archive/explorations/other_sets_search.py
"""
from itertools import combinations
from pathlib import Path

import numpy as np

source = (Path(__file__).resolve().parents[2].joinpath("analysis", "pooled_check.py")).read_text()
exec(source.split("# ---- leave one set out")[0].replace("__file__", repr(str(Path(__file__).resolve().parents[2].joinpath("analysis", "pooled_check.py")))))

others = [k for k in sets if not k.startswith("MAGI-1")]
pool, true, exp = sets["MAGI-1 4.5B"]
experiments = np.array(sorted(set(exp)))
halves = [set(np.random.default_rng(r).choice(experiments, 33, replace=False)) for r in range(REPEATS)]
fmt = lambda c: ", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in c)      # noqa: E731


def ci(values):
    low, high = interval(values, exp, np.random.default_rng(0))
    return f"{values.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


rows = []
for size in range(1, len(others) + 1):
    for combo in combinations(others, size):
        choice = choose([(sets[k][0], sets[k][1]) for k in combo])
        full = gains(choice, pool, true)
        per_repeat = []
        for half in halves:
            g = np.zeros(len(true))
            for tuned_on in (True, False):
                parts = []
                for k in combo:
                    p, t, e = sets[k]
                    keep = np.array([(x in half) == tuned_on for x in e])
                    parts.append(({n: v[keep] for n, v in p.items()}, t[keep]))
                test = np.array([(x in half) != tuned_on for x in exp])
                g[test] = gains(choose(parts), {n: v[test] for n, v in pool.items()}, true[test])
            per_repeat.append(g)
        held = np.mean(per_repeat, 0)
        rows.append((held.mean(), " + ".join(combo), ci(full), ci(held), fmt(choice)))
        print(f"{rows[-1][1]:70s} A {rows[-1][2]:22s} B {rows[-1][3]}", flush=True)

lines = ["Judges chosen without any MAGI-1 videos, every combination of the 5 other sets, tested on MAGI-1 4.5B",
         "(66 center scenarios x seeds 0-7). Sorted by B. Gain = pick minus random pick, 95% CI resampling experiments.",
         "For reference: frozen judge (24B, all views) +4.46; 24B held-out halves +4.05; 24B center only +3.59 (A), +3.98 (B).",
         "Choosing the best row here by its 4.5B gain would be tuning on the test set.", "",
         f"{'tuning sets':70s} {'A: chosen on all':>24s} {'B: held-out halves':>24s}   A chose"]
for _, combo, a, b, chosen in sorted(rows, reverse=True):
    lines.append(f"{combo:70s} {a:>24s} {b:>24s}   {chosen}")
text = "\n".join(lines) + "\n"
(PROJECT / "outputs/pooled_check/other_sets_search.txt").write_text(text)
print(text)
