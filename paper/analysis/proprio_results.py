"""The Proprio baseline (Table 1). Does MAGI-1's own self-score pick better first seconds than a random pick?
Follows the fixed test rule in outputs/proprio/test_rule.txt.

    python analysis/proprio_results.py

Reads data/proprio_videos/proprio_4.5B/gpu*/<scenario>/candidate_<seed>.npz (from paper/generation/proprio_magi.py).
Score per candidate: mean over 4 noise levels of 0.2 x global + 0.8 x motion error, lower is better.
Writes outputs/proprio/summary.txt and proprio_scores.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
FOLDER, OUT = P / "data/proprio_videos/proprio_4.5B", P / "outputs/proprio"
SEEDS, N_BOOT, LAMBDA = list(range(8)), 10000, 0.2

true = pd.read_csv(P / "outputs/magi_4.5B/distill_4.5B_main/per_video_scores.csv", index_col=0)
true = true[true.index.str.contains("perspective-center")][[str(s) for s in SEEDS]].dropna()
assert true.shape == (66, 8)
scenarios, values = list(true.index), true.to_numpy()

parts = {"global": np.full((66, 8), np.nan), "motion": np.full((66, 8), np.nan)}
for i, scenario in enumerate(scenarios):
    for seed in SEEDS:
        found = list(FOLDER.glob(f"gpu*/{scenario}/candidate_{seed:03d}.npz"))
        if found:
            saved = np.load(found[0])
            parts["global"][i, seed] = saved["global_"].mean()           # mean over draws, then over levels
            parts["motion"][i, seed] = saved["motion"].mean()
missing = int(np.isnan(parts["global"]).sum())
if missing:
    raise SystemExit(f"{missing} of 528 candidates not scored yet. Make them first with paper/generation/launch.sh.")
scores = {"Proprio-style (0.2 global + 0.8 motion)": LAMBDA * parts["global"] + (1 - LAMBDA) * parts["motion"],
          "global only": parts["global"], "motion only": parts["motion"]}
pd.DataFrame(scores["Proprio-style (0.2 global + 0.8 motion)"], index=scenarios, columns=SEEDS).to_csv(OUT / "proprio_scores.csv")


def row(name, score, n=8):
    t, s = values[:, :n], score[:, :n]
    pick = t[np.arange(66), s.argmin(1)]
    gain = pick - t.mean(1)
    rng = np.random.default_rng(0)
    boot = [gain[rng.integers(0, 66, 66)].mean() for _ in range(N_BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return f"{name:44s} N={n}  pick {pick.mean():6.2f}   gain {gain.mean():+6.2f}  [{low:+6.2f}, {high:+6.2f}]"


main = scores["Proprio-style (0.2 global + 0.8 motion)"]
lines = ["Proprio-style self-score of MAGI-1 4.5B-distill on the first second, 66 center scenarios x seeds 0-7.",
         "Lowest score is picked. Gain = pick minus random pick, 95% CI resampling experiments.", "",
         f"random pick {values.mean(1).mean():.2f}, oracle {values.max(1).mean():.2f}", "",
         row("Proprio-style (main number)", main)]
lines += [row(name, s) for name, s in scores.items() if not name.startswith("Proprio")]
lines += ["", "Seeds 0 to N-1:"] + [row("Proprio-style", main, n) for n in (2, 4)]
judge = pd.read_csv(P / "outputs/magi_4.5B/distill_4.5B_main/judge_scores.csv", index_col=0).loc[scenarios, [str(s) for s in SEEDS]].to_numpy()
lines += ["", f"same pick as the frozen judge: {(main.argmin(1) == judge.argmax(1)).mean():.0%} (chance 12.5%)"]
text = "\n".join(lines) + "\n"
(OUT / "summary.txt").write_text(text)
print(text)
