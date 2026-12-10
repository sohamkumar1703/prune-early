"""Table 5. Can the judge decide even earlier, from MAGI-1's guesses of the first second before it is finished?
Follows the fixed test rule in outputs/early_guesses/test_rule.txt. Run check_preview.py first.

    python analysis/preview_results.py

Guesses at noise levels t = 0.02, 0.10 and 0.30, and t = 1.00 (the finished first second of the main run).
Writes outputs/early_guesses/preview_results_8.txt and preview_judge_scores_8.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(PROJECT.parent / "external" / "GeoPhys"), str(PROJECT)]
from prune_early import frozen_judge as fj        # noqa: E402  frozen, do not edit

PREVIEWS = PROJECT / "data/early_guesses/preview_4.5B"
MAIN_VIDEOS = PROJECT / "data/videos/distill_4.5B"
OUT = PROJECT / "outputs/early_guesses"
N = int(__import__("os").environ.get("N", 8))   # seeds 0 to N-1, 8 is Table 5 of the report
SEEDS = list(range(N))
SUFFIX = f"_{N}"
LEVELS = ["0.02", "0.10", "0.30", "1.00"]
N_BOOT = 10000

true = pd.read_csv(PROJECT / "outputs/magi_4.5B/distill_4.5B_main/per_video_scores.csv", index_col=0)
true = true[true.index.str.contains("perspective-center")][[str(s) for s in SEEDS]]
assert true.shape == (66, N) and true.notna().all().all()
scenarios = list(true.index)


def video(scenario, seed, level):
    if level == "1.00":
        return next(MAIN_VIDEOS.glob(f"gpu*/120f/{scenario}/candidate_{seed:03d}.mp4"))
    return next(PREVIEWS.glob(f"gpu*/{scenario}/candidate_{seed:03d}_t{level}.mp4"), None)


missing = [(s, seed, lv) for s in scenarios for seed in SEEDS for lv in LEVELS[:3] if video(s, seed, lv) is None]
if missing:
    sys.exit(f"{len(missing)} previews missing, e.g. {missing[:3]}. Make them first with paper/generation/launch.sh.")


def judge_one(scenario, level):
    return scenario, level, fj.score([video(scenario, seed, level) for seed in SEEDS])


judge = {lv: pd.DataFrame(index=scenarios, columns=SEEDS, dtype=float) for lv in LEVELS}
for scenario, level, values in Parallel(n_jobs=4)(delayed(judge_one)(s, lv) for s in scenarios for lv in LEVELS):
    judge[level].loc[scenario] = values
pd.concat(judge, names=["t"]).to_csv(OUT / f"preview_judge_scores{SUFFIX}.csv")

# timing: when each preview is ready, as a share of the same video's full main run. Timed on seeds 0-3, as the test
# rule names (Table 5). A few seed 4-7 runs were slow, which raises their mean but not their median.
TIMING_SEEDS = [s for s in SEEDS if s < 4]
preview_time = pd.concat([pd.read_csv(f) for f in PREVIEWS.glob("gpu*/preview_timing.csv")])
preview_time = preview_time[preview_time.scenario_id.isin(scenarios) & preview_time.seed.isin(TIMING_SEEDS)]
preview_time = preview_time.drop_duplicates(["scenario_id", "seed", "t"])      # two candidates were recorded twice
main_time = pd.concat([pd.read_csv(f) for f in MAIN_VIDEOS.glob("gpu*/timing.csv")])
main_time = main_time[main_time.scenario_id.isin(scenarios) & main_time.seed.isin(SEEDS) & (main_time.num_frames == 120)]
main_time = main_time.set_index(["scenario_id", "seed"])                         # full 5 s runs only, not the 1 s pilot
first_chunk = main_time.seconds_when_each_chunk_ready.str.split("/").str[0].astype(float)
share = {}
for level in LEVELS[:3]:
    part = preview_time[preview_time.t.round(2) == float(level)].set_index(["scenario_id", "seed"])
    share[level] = (part.seconds_ready / main_time.seconds_total.loc[part.index]).mean()
share["1.00"] = (first_chunk / main_time.seconds_total).mean()

values = true.to_numpy()
rows = np.arange(len(scenarios))
reference_pick = judge["1.00"].to_numpy().argmax(1)
lines = ["Frozen judge on MAGI-1's early previews of the first second. MAGI-1 4.5B-distill, 66 center",
         f"scenarios x {N} candidates (seeds 0-{N - 1}). Gain = judge pick minus random pick (true main-run scores), 95% CI",
         f"resampling experiments. t = 1.00 is the finished first second (main run). Keep 1 of {N}, survivor resumes.", "",
         f"random pick {values.mean(1).mean():.2f}, best of {N} {values.max(1).mean():.2f}", "",
         f"{'t':>5}  {'gain':>24}  {'same pick as t=1.00':>20}  {'ready at (share of run)':>24}  {'GPU time saved':>15}"]
for level in LEVELS:
    pick = judge[level].to_numpy().argmax(1)
    gain = values[rows, pick] - values.mean(1)
    rng = np.random.default_rng(0)
    boot = [gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(N_BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])
    f = share[level]
    saved = 1 - (N * f + 1 * (1 - f)) / N
    lines.append(f"{level:>5}  {gain.mean():+6.2f} [{low:+6.2f}, {high:+6.2f}]   {(pick == reference_pick).mean():>19.0%}"
                 f"  {f:>24.1%}  {saved:>15.0%}")
lines += ["", "Main number (fixed in advance): the t = 0.30 row, next to the t = 1.00 row."]
text = "\n".join(lines) + "\n"
(OUT / f"preview_results{SUFFIX}.txt").write_text(text)
print(text)
