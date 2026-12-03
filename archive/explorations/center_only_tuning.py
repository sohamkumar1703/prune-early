"""Choose the judge's 3 signals on MAGI-1 24B CENTER-camera videos only (66 of the 198 scenarios), test on MAGI-1 4.5B.
A check; the frozen judge (chosen on all 198) is unchanged. Same greedy recipe and signal pool as analysis/pooled_check.py,
whose loading code this reuses.
  A. chosen on all 66 24B center scenarios, tested on all 66 4.5B scenarios (same experiments, new model and videos)
  B. chosen on half of the experiments, tested on the other half, 10 halvings both ways
For comparison, B is also run choosing on all three 24B views of the same half (the held-out recipe behind +4.05).
Gain = pick minus random pick on 4.5B seeds 0-7, 95% CI resampling experiments.

    python archive/explorations/center_only_tuning.py
"""
from pathlib import Path

import numpy as np

source = (Path(__file__).resolve().parents[2].joinpath("analysis", "pooled_check.py")).read_text()
exec(source.split("# ---- leave one set out")[0].replace("__file__", repr(str(Path(__file__).resolve().parents[2].joinpath("analysis", "pooled_check.py")))))

p24, t24, e24 = sets["MAGI-1 24B"]
center24 = np.array(["perspective-center" in s for s in scen_24b])
pool, true, exp = sets["MAGI-1 4.5B"]
rng = np.random.default_rng(0)
fmt = lambda c: ", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in c)      # noqa: E731


def restrict(rows):
    return ({n: v[rows] for n, v in p24.items()}, t24[rows])


def show(label, values):
    low, high = interval(values, exp, rng)
    return f"{label:56s} {values.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


choice_a = choose([restrict(center24)])
experiments = np.array(sorted(set(exp)))
held = {"center": [], "all views": []}
for repeat in range(REPEATS):
    half = set(np.random.default_rng(repeat).choice(experiments, 33, replace=False))
    g = {k: np.zeros(len(true)) for k in held}
    for tuned_on in (True, False):
        in_half = np.array([(x in half) == tuned_on for x in e24])
        test = np.array([(x in half) != tuned_on for x in exp])
        sub = {n: v[test] for n, v in pool.items()}
        g["center"][test] = gains(choose([restrict(in_half & center24)]), sub, true[test])
        g["all views"][test] = gains(choose([restrict(in_half)]), sub, true[test])
    for k in held:
        held[k].append(g[k])

lines = ["Judge chosen on MAGI-1 24B center-camera videos only, tested on MAGI-1 4.5B, 66 center scenarios x seeds 0-7.",
         "Gain = pick minus random pick, 95% CI resampling experiments.", "",
         show("frozen judge (chosen on all 198 24B scenarios)", gains(FROZEN, pool, true)),
         show("A. chosen on all 66 24B center scenarios", gains(choice_a, pool, true)),
         f"   chose: {fmt(choice_a)}",
         show("B. chosen on 24B center, half the experiments, held out", np.mean(held["center"], 0)),
         show("   same, chosen on all three 24B views (the +4.05 recipe)", np.mean(held["all views"], 0))]
text = "\n".join(lines) + "\n"
(PROJECT / "outputs/pooled_check/center_only_tuning.txt").write_text(text)
print(text)
