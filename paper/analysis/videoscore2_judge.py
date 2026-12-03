"""VideoScore2 baseline, part 3 (Table 1). Gain of VideoScore2's pick over a random pick, following the fixed test
rule in outputs/videoscore2/test_rule.txt. Reads the scores written by paper/generation/run_videoscore2.sh.

    python analysis/videoscore2_judge.py

Writes outputs/videoscore2/summary.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(P.parent / "external" / "GeoPhys"), str(P)]
from geophys.ensemble import z_mad                     # noqa: E402  (the frozen judge's rescaling)
from prune_early import early_signals as es            # noqa: E402

VS2_DIR, N_BOOT = P / "outputs/videoscore2", 10000
FROZEN = ["consensus_overlap", "area", "consensus_corr"]


def experiment_of(scenario):
    return scenario.split("_", 2)[2].removesuffix(".mp4")


def agreement(verdict, true):
    r1 = np.argsort(np.argsort(verdict, 1), 1).astype(float)
    r2 = np.argsort(np.argsort(true, 1), 1).astype(float)
    r1 -= r1.mean(1, keepdims=True); r2 -= r2.mean(1, keepdims=True)
    d = np.sqrt((r1 ** 2).sum(1) * (r2 ** 2).sum(1))
    return np.mean(np.where(d > 0, (r1 * r2).sum(1) / np.where(d > 0, d, 1), 0))


def gain(verdict, true):
    return true[np.arange(len(true)), verdict.argmax(1)] - true.mean(1)


def interval(values, experiments, rng):
    groups = [np.where(experiments == e)[0] for e in sorted(set(experiments))]
    boot = [values[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].mean()
            for _ in range(N_BOOT)]
    return np.percentile(boot, [2.5, 97.5])


# conditioning (real past) grids, for the frozen judge's signals
table_24b = pd.read_csv(P.parent / "external/GeoPhys/data/magi_v2v_16_per_seed_24fps.csv")
number_24b = {s[:4]: i for i, s in enumerate(table_24b["scenario_id"])}
past_all = np.load(P / "outputs/signals_24B/motion_grids.npz")["past"]

main = pd.read_csv(P / "outputs/magi_4.5B/distill_4.5B_main/per_video_scores.csv", index_col=0)
main = main[main.index.str.contains("perspective-center")].dropna()
center = list(main.index)
sets = {"magi45": ("MAGI-1 4.5B", center, main.to_numpy(),
                   np.load(P / "outputs/magi_4.5B/distill_4.5B_main/motion_grids_5s.npz")["attempts"][:, :, :24])}

grids_24b = np.load(P / "outputs/signals_24B/motion_grids.npz")
row_24b = {s: i for i, s in enumerate(grids_24b["scenarios"])}
scen_24b = list(table_24b["scenario_id"])
sets["magi24b"] = ("MAGI-1 24B (frozen judge chosen here: only A is a fair test)", scen_24b,
                   table_24b.set_index("scenario_id").loc[scen_24b].to_numpy(dtype=float),
                   grids_24b["attempts"][[row_24b[s] for s in scen_24b]][:, :, :24])

lines = ["VideoScore2 on the first second (outputs/videoscore2/test_rule.txt). Gain = pick minus random, 95% CI resampling "
         "experiments. Nothing tuned."]
for name, (label, scen, true, grids) in sets.items():
    files = sorted((VS2_DIR / "scores").glob(f"{name}_shard*.csv"))
    if not files:
        lines.append(f"\n{label}: no scores yet"); continue
    vs2 = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("clip")
    if len(vs2) < true.size:
        lines.append(f"\n{label}: only {len(vs2)} of {true.size} clips scored"); continue
    rng = np.random.default_rng(0)          # per set, so a set's numbers do not depend on the sets before it
    experiments = np.array([experiment_of(s) for s in scen])
    past = past_all[[number_24b[s[:4]] for s in scen]]
    pool = {k.removeprefix("pixel motion "): v for k, v in es.pixel_motion_signals(grids, past, 1.0).items()}
    frozen = sum(pool[k] for k in FROZEN)

    def matrix(column):
        # round: differences below 0.001 are bf16 noise (smoke test: 2.9999996 vs 3.0000000), so they count as ties
        m = vs2.pivot(index="scenario_id", columns="run", values=column).loc[scen].to_numpy(dtype=float).round(3)
        missing = np.isnan(m)
        medians = np.nanmedian(np.where(missing.all(1, keepdims=True), 0, m), 1, keepdims=True)
        return np.where(missing, medians, m), missing.mean()

    physics, missing = matrix("physics_expected")
    lines.append(f"\n{label} ({true.shape[0]} scenarios x {true.shape[1]} candidates), physics score missing for "
                 f"{missing:.1%} of clips, mean {vs2.n_tokens.mean():.0f} tokens, {vs2.seconds.mean():.1f} s per clip")
    rows = [("frozen judge", gain(frozen, true))]
    for column, text in (("physics_expected", "A  physics alone"), ("visual_expected", "   visual quality alone"),
                         ("align_expected", "   text alignment alone")):
        m, _ = matrix(column)
        rows.append((text, gain(m + 1e-6 * rng.standard_normal(m.shape), true)))   # tiny noise breaks ties at random
    combined = frozen + np.nan_to_num(z_mad(physics))
    rows.append(("   frozen + physics", gain(combined, true)))
    rows.append(("B  frozen + physics minus frozen", gain(combined, true) - gain(frozen, true)))
    for text, values in rows:
        low, high = interval(values, experiments, rng)
        lines.append(f"  {text:34s} {values.mean():+.2f}  [{low:+.2f}, {high:+.2f}]")
    lines.append(f"  rank agreement with the true score: physics {agreement(physics, true):+.3f}, "
                 f"frozen {agreement(frozen, true):+.3f}")

text = "\n".join(lines) + "\n"
(VS2_DIR / "summary.txt").write_text(text)
print(text)
