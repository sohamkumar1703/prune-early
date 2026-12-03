"""Choose the judge's 3 signals on MAGI-1 24B graded with the official Physics-IQ Verified scorer, with the same
recipe as the frozen judge, and test on 4.5B (seeds 0-7 and 8-15). The frozen judge is not changed.

    python analysis/tune_on_verified_24b.py

Writes outputs/magi_24B/verified_tuning.txt
"""
from pathlib import Path

import numpy as np

src = Path(__file__).with_name("tune_on_45b.py").read_text()
exec(src.split("options = [(f")[0].replace("__file__", repr(str(Path(__file__).with_name("tune_on_45b.py")))))

official = pd.read_csv(PROJECT / "outputs/magi_24B/magi24b/per_video_scores.csv", index_col=0)
official.columns = official.columns.astype(int)
official = official.loc[scen_24b, list(range(16))]
assert official.notna().all().all(), "official 24B scores incomplete"
dev_v = (dev[0], official.to_numpy(float), dev[2])
test_sets = {"4.5B seeds 0-7 (main test)": halves8[0], "4.5B seeds 8-15": halves8[1]}

beta, used = fit_greedy([(dev_v[0], dev_v[1], 1.0)], 3)
names = ", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in used)
lines = ["Signals chosen on MAGI-1 24B graded with the official Physics-IQ Verified scorer (3 signals, frozen recipe).",
         f"chosen: {names}", f"frozen: +consensus_overlap, +area, +consensus_corr", "",
         f"{'set':34s} {'verified-tuned judge':>24s} {'frozen judge':>24s}",
         f"{'24B, official scores (in-sample)':34s} {ci(beta, dev_v):>24s} {ci(frozen_beta, dev_v):>24s}"]
for name, data in test_sets.items():
    lines.append(f"{name:34s} {ci(beta, data):>24s} {ci(frozen_beta, data):>24s}")

# held-out: choose on 24B of half the experiments, test on 4.5B (seeds 0-7) of the other half
experiments = np.array(sorted(set(exp16)))
per_split = []
for r in range(REPEATS):
    half = set(np.random.default_rng(r).choice(experiments, 33, replace=False))
    g = np.zeros(len(exp16))
    for tune_in in (half, set(experiments) - half):
        p, t, _ = restrict(dev_v, np.isin(dev_v[2], list(tune_in)))
        b, _ = fit_greedy([(p, t, 1.0)], 3)
        out = ~np.isin(exp16, list(tune_in))
        g[out] = judge_gain(b, restrict(halves8[0], out))
    per_split.append(g)
held = np.mean(per_split, 0)
low, high = interval(held, exp16, np.random.default_rng(0))
lines.append(f"{'held-out halves, 4.5B seeds 0-7':34s} {f'{held.mean():+.2f} [{low:+.2f}, {high:+.2f}]':>24s}")
text = "\n".join(lines) + "\n"
(PROJECT / "outputs/magi_24B/verified_tuning.txt").write_text(text)
print(text)
