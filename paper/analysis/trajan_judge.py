"""The TRAJAN baseline (Table 1), following the fixed test rule in outputs/trajan/test_rule.txt.

A. TRAJAN alone. A higher Average Jaccard is kept, as in the TRAJAN paper, nothing is tuned.
B. TRAJAN as an extra signal. The judge's recipe is rerun on MAGI-1 24B with TRAJAN added, then tested on 4.5B.

    python analysis/trajan_judge.py

Reads outputs/trajan/trajan_<set>.csv (from paper/generation/run_trajan.sh). Writes outputs/trajan/trajan_summary.txt
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

src = Path(__file__).with_name("tune_on_45b.py").read_text()
exec(src.split("options = [(f")[0].replace("__file__", repr(str(Path(__file__).with_name("tune_on_45b.py")))))
from geophys.ensemble import z_mad   # noqa: E402  (the judge's rescaling)

TRAJAN_DIR = PROJECT / "outputs/trajan"


def load(which, scen, seeds):
    files = sorted(glob.glob(str(TRAJAN_DIR / f"trajan_{which}*.csv")))
    assert files, f"no TRAJAN scores for {which} in {TRAJAN_DIR}"
    t = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(["scenario", "seed"])
    m = t.pivot(index="scenario", columns="seed", values="aj").reindex(index=scen, columns=seeds)
    return m.to_numpy(float)


aj24 = load("24b", scen_24b, list(range(16)))
aj45 = load("45b", scen16, list(range(16)))
missing = {"24B": int(np.isnan(aj24).sum()), "4.5B": int(np.isnan(aj45).sum())}
official = pd.read_csv(PROJECT / "outputs/magi_24B/magi24b/per_video_scores.csv", index_col=0)
official.columns = official.columns.astype(int)
official = official.loc[scen_24b, list(range(16))].to_numpy(float)

lines = ["TRAJAN (Average Jaccard of reconstructed point tracks, first second).",
         f"missing scores: {missing} (scenarios with any missing candidate are left out)", "",
         "A. TRAJAN alone (higher = keep), nothing tuned"]


def gain_ci(verdict, true, exp):
    ok = ~np.isnan(verdict).any(1)
    g = true[ok][np.arange(ok.sum()), np.nan_to_num(verdict[ok]).argmax(1)] - true[ok].mean(1)
    low, high = interval(g, exp[ok], np.random.default_rng(0))
    return f"{g.mean():+.2f} [{low:+.2f}, {high:+.2f}]  ({ok.sum()} scenarios)"


tests = {"24B, official scores": (aj24, official, dev[2], dev[0]),
         "24B, GeoPhys released scores": (aj24, dev[1], dev[2], dev[0]),
         "4.5B seeds 0-7 (main test)": (aj45[:, :8], halves8[0][1], exp16, halves8[0][0]),
         "4.5B seeds 8-15": (aj45[:, 8:], halves8[1][1], exp16, halves8[1][0])}
lines.append(f"  {'set':32s} {'TRAJAN alone':>34s} {'frozen judge':>26s}")
for name, (aj, true, exp, pool) in tests.items():
    frozen = np.stack([pool[n] for n in NAMES], -1) @ frozen_beta
    lines.append(f"  {name:32s} {gain_ci(aj, true, exp):>34s} {gain_ci(frozen, true, exp):>26s}")

# B. TRAJAN as a 12th signal in the frozen recipe, chosen on 24B (released scores)
lines += ["", "B. frozen recipe with TRAJAN as a 12th signal (greedy 3 on 24B, GeoPhys released scores)"]
NAMES.append("trajan")
pool24 = dict(dev[0]); pool24["trajan"] = np.nan_to_num(z_mad(aj24))
beta, used = fit_greedy([(pool24, dev[1], 1.0)], 3)
lines.append("  chosen: " + ", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in used)
             + ("   (TRAJAN not picked, so B = the frozen judge)" if "trajan" not in [n for n, _ in used] else ""))
for name, (aj, true, exp, pool) in list(tests.items())[2:]:
    p = dict(pool); p["trajan"] = np.nan_to_num(z_mad(aj))
    v = np.stack([p[n] for n in NAMES], -1) @ beta
    lines.append(f"  {name:32s} {gain_ci(v, true, exp):>34s}")
text = "\n".join(lines) + "\n"
(TRAJAN_DIR / "trajan_summary.txt").write_text(text)
print(text)
