"""Choose the judge's 3 signals WITHOUT any MAGI-1 videos, test on MAGI-1 4.5B. A check; the frozen judge is unchanged.

Tuning sets: Kandinsky-WM and Cosmos3-Nano (leaderboard), Cosmos3 Super and Nano (step 4b), SkyReels-V2 1.3B (step 7).
Same greedy recipe and signal pool as analysis/pooled_check.py, whose loading code this reuses.
  A. tune on all experiments of those sets, test on all 66 4.5B scenarios (no MAGI-1 at tuning, same experiments)
  B. tune on half of the experiments, test on the other half, 10 halvings both ways (no MAGI-1, no shared experiments)
Gain = pick minus random pick on 4.5B seeds 0-7, 95% CI resampling experiments.

    python archive/explorations/no_magi_tuning.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

source = (Path(__file__).resolve().parents[2].joinpath("analysis", "pooled_check.py")).read_text()
exec(source.split("# ---- leave one set out")[0].replace("__file__", repr(str(Path(__file__).resolve().parents[2].joinpath("analysis", "pooled_check.py")))))

tuning = [k for k in sets if not k.startswith("MAGI-1")]
pool, true, exp = sets["MAGI-1 4.5B"]
rng = np.random.default_rng(0)


def show(label, values):
    low, high = interval(values, exp, rng)
    return f"{label:52s} {values.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


choice_a = choose([(p, t) for k, (p, t, e) in sets.items() if k in tuning])
gain_a = gains(choice_a, pool, true)

experiments = np.array(sorted(set(exp)))
per_repeat, picks = [], []
for repeat in range(REPEATS):
    half = set(np.random.default_rng(repeat).choice(experiments, 33, replace=False))
    g = np.zeros(len(true))
    for tuned_on in (True, False):
        parts = []
        for k in tuning:
            p, t, e = sets[k]
            rows = np.array([(x in half) == tuned_on for x in e])
            parts.append(({n: v[rows] for n, v in p.items()}, t[rows]))
        test = np.array([(x in half) != tuned_on for x in exp])
        c = choose(parts)
        picks.append(", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in c))
        g[test] = gains(c, {n: v[test] for n, v in pool.items()}, true[test])
    per_repeat.append(g)
gain_b = np.mean(per_repeat, 0)

fmt = lambda c: ", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in c)      # noqa: E731
lines = ["Judge chosen without any MAGI-1 videos (Kandinsky-WM, Cosmos3 x3, SkyReels-V2), tested on MAGI-1 4.5B,",
         "66 center scenarios x seeds 0-7. Gain = pick minus random pick, 95% CI resampling experiments.", "",
         show("frozen judge (chosen on all of MAGI-1 24B)", gains(FROZEN, pool, true)),
         show("A. chosen on all experiments of the other models", gain_a),
         f"   chose: {fmt(choice_a)}",
         show("B. chosen on half the experiments, tested on the rest", gain_b),
         "   most common choice: " + pd.Series(picks).value_counts().index[0]
         + f" ({pd.Series(picks).value_counts().iloc[0]} of {len(picks)})"]
text = "\n".join(lines) + "\n"
(PROJECT / "outputs/pooled_check/no_magi_tuning.txt").write_text(text)
print(text)
