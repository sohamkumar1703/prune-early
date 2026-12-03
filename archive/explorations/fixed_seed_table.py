"""Every judge with N = 2, 4, 8, 12, 16 candidates, using seeds 0 to N-1 (the step 12 rule), score and gain.

    python archive/explorations/fixed_seed_table.py

MAGI-1 4.5B, 66 center scenarios, the 16-seed folder. Each judge sees only the N candidates of the run, so the
consensus signals and GeoPhys++'s within-scenario fusion are recomputed for each N. Score = mean Physics-IQ score of
the pick, gain = pick minus random pick (the mean of the N candidates), 95% CI resampling experiments.
Rows that need seeds 8-15 (GeoPhys++, V-JEPA 2) are filled once those runs exist:
  outputs/num_candidates/geophys_more/   analysis/geophys_our_videos.py ... --seeds 8-15, then analysis/geophys_first_second.py --more
  outputs/num_candidates/vjepa_more/     analysis/vjepa_surprise.py --more
VideoScore2 exists only for seeds 0-7. Writes outputs/num_candidates/fixed_seed_table.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(P), str(P / "external" / "GeoPhys")]
from prune_early import frozen_judge as fj          # noqa: E402  (frozen in step 4: do not edit)
from prune_early import early_signals as es         # noqa: E402

STEP12, MAIN = P / "outputs/num_candidates", P / "outputs/magi_4.5B/distill_4.5B_main"
SIZES, N_BOOT = (2, 4, 8, 12, 16), 10000

scores = pd.read_csv(STEP12 / "distill_4.5B_16seeds/per_video_scores.csv", index_col=0)
scores.columns = scores.columns.astype(int)
scores = scores[scores.index.str.contains("perspective-center")].dropna()
scenarios, true = list(scores.index), scores.to_numpy()
assert true.shape == (66, 16)
grids = np.load(STEP12 / "distill_4.5B_16seeds/first_second_grids_16seeds.npy")      # by analysis/by_candidates_random_sets.py
# single-signal rows as in Table 1 (analysis/simple_baselines.py): the step 3 signal code on 0-255 grids
table_24b = pd.read_csv(P / "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv")
number_24b = {s[:4]: i for i, s in enumerate(table_24b["scenario_id"])}
past = np.load(P / "outputs/signals_24B/motion_grids.npz")["past"][[number_24b[s[:4]] for s in scenarios]]
grids_255 = (grids * 255).round().astype(np.uint8)

# lower-is-better verdicts, [66, 16] with NaN where not available
verdicts = {}
try:
    from geophys.ensemble import fuse
    import json
    config = json.load(open(P / "external/GeoPhys/configs/geophys_plusplus_physicsiq.json"))
    first = pd.read_csv(MAIN / "geophys_scores.csv", index_col=0).index
    for label, a, b in (("GeoPhys++, 1 s", "geophys_members_1s.npy", "geophys_members_1s.npy"),
                        ("GeoPhys++, 5 s", "geophys_members.npy", "geophys_members_5s.npy")):
        members = np.full((28, 66, 16), np.nan)
        members[:, :, :8] = np.load(MAIN / a)[:, [list(first).index(s) for s in scenarios]]
        if (STEP12 / "geophys_more" / b).exists():
            second = pd.read_csv(STEP12 / "geophys_more/geophys_scores.csv", index_col=0).index
            members[:, :, 8:] = np.load(STEP12 / "geophys_more" / b)[:, [list(second).index(s) for s in scenarios]]
        verdicts[label] = ("fuse", members)
except ImportError:
    pass
for label, seconds in (("V-JEPA 2 surprise, 1 s", 1), ("V-JEPA 2 surprise, 5 s", 5)):
    table = np.full((66, 16), np.nan)
    for folder, seeds in ((MAIN / "vjepa_surprise", slice(0, 8)), (STEP12 / "vjepa_more", slice(8, 16))):
        for i, s in enumerate(scenarios):
            if (folder / f"{s}.npz").exists():
                table[i, seeds] = np.load(folder / f"{s}.npz")["mean"][:, :2 * seconds].mean(1)
    verdicts[label] = ("lower", table)
vs2 = pd.concat([pd.read_csv(f) for f in sorted((P / "outputs/videoscore2/scores").glob("magi45_shard*.csv"))])
vs2 = vs2.drop_duplicates("clip").pivot(index="scenario_id", columns="run", values="physics_expected")
main_order = list(pd.read_csv(MAIN / "per_video_scores.csv", index_col=0).filter(like="perspective-center", axis=0).dropna().index)
noise = pd.DataFrame(1e-6 * np.random.default_rng(0).standard_normal((66, 8)), index=main_order)   # analysis/videoscore2_judge.py's tie-break
table = np.full((66, 16), np.nan)
table[:, :8] = -(vs2.loc[scenarios].to_numpy(dtype=float).round(3) + noise.loc[scenarios].to_numpy())   # higher is better
verdicts["VideoScore2, 1 s"] = ("lower", table)


def result(pick, n):
    t = true[:, :n]
    gain = t[np.arange(66), pick] - t.mean(1)
    rng = np.random.default_rng(0)
    boot = [gain[rng.integers(0, 66, 66)].mean() for _ in range(N_BOOT)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return t[np.arange(66), pick].mean(), gain.mean(), low, high


rows = {}
for n in SIZES:
    t = true[:, :n]
    pool = {k.removeprefix("pixel motion "): v for k, v in es.pixel_motion_signals(grids_255[:, :n], past, 1.0).items()}
    judge = np.stack([fj.score_from_grids(list(grids[i, :n])) for i in range(66)])
    picks = {"Most motion, 1 s": pool["area"].argmax(1),
             "Consensus overlap, 1 s": pool["consensus_overlap"].argmax(1),
             "Consensus correlation, 1 s": pool["consensus_corr"].argmax(1),
             "Our judge, 1 s": judge.argmax(1), "Oracle": t.argmax(1)}
    for label, (kind, values) in verdicts.items():
        v = values[:, :n] if kind == "lower" else values[:, :, :n]
        missing = np.isnan(v).all(0) if kind == "fuse" else np.isnan(v)   # GeoPhys++ allows an empty member
        if missing.any():                                                 # a video not scored yet
            continue
        picks[label] = (np.asarray(fuse(list(v), config["fusion"])) if kind == "fuse" else v).argmin(1)
    rows.setdefault("Random", {})[n] = (t.mean(), 0.0, 0.0, 0.0)
    for label, pick in picks.items():
        rows.setdefault(label, {})[n] = result(pick, n)

assert abs(rows["Our judge, 1 s"][8][1] - 4.46) < 0.01        # reproduces the main test

order = ["V-JEPA 2 surprise, 1 s", "V-JEPA 2 surprise, 5 s", "Random", "Most motion, 1 s", "Consensus overlap, 1 s",
         "Consensus correlation, 1 s", "VideoScore2, 1 s", "GeoPhys++, 1 s", "GeoPhys++, 5 s", "Our judge, 1 s", "Oracle"]
head = f"{'':28s}" + "".join(f"{'N = ' + str(n):>17s}" for n in SIZES)
lines = ["Every judge with seeds 0 to N-1, MAGI-1 4.5B, 66 center scenarios. Each cell: score of the pick (gain over a",
         "random pick). '--' = not available for these seeds yet. 95% CI of the judge's gain below.", "", head]
for label in order:
    cells = "".join(f"{rows[label][n][0]:9.2f} ({rows[label][n][1]:+5.2f})" if n in rows.get(label, {}) else f"{'--':>17s}"
                    for n in SIZES)
    lines.append(f"{label:28s}{cells}")
lines += ["", "Our judge, gain 95% CI:  " + "   ".join(f"N = {n}: [{rows['Our judge, 1 s'][n][2]:+.2f}, "
                                                    f"{rows['Our judge, 1 s'][n][3]:+.2f}]" for n in SIZES)]
text = "\n".join(lines) + "\n"
(STEP12 / "fixed_seed_table.txt").write_text(text)
print(text)
