"""The judge chosen on Cosmos3-Super videos (step 4b, 66 center scenarios x 4 candidates), tested on MAGI-1 24B and 4.5B.

Same greedy 3-signal recipe and 11-signal pool as analysis/pooled_check.py (whose loading code this reuses), chosen on all
Cosmos3-Super scenarios. This set was singled out after trying all 31 combinations of non-MAGI-1 sets on 4.5B seeds 0-7
(archive/explorations/other_sets_search.py), so 4.5B seeds 0-7 is NOT a clean test of it. Clean tests: MAGI-1 24B (all 198 scenarios,
never used for this choice) and 4.5B seeds 8-15. Gain = pick minus random pick, 95% CI resampling experiments.

    python archive/explorations/cosmos_super_judge.py
"""
from pathlib import Path

import numpy as np

source = (Path(__file__).resolve().parents[2].joinpath("analysis", "pooled_check.py")).read_text()
exec(source.split("# ---- leave one set out")[0].replace("__file__", repr(str(Path(__file__).resolve().parents[2].joinpath("analysis", "pooled_check.py")))))

choice = choose([sets["Cosmos3-Super"][:2]])
fmt = ", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in choice)

# MAGI-1 4.5B seeds 0-15 from the cached first-second grids (analysis/by_candidates_random_sets.py)
P16 = PROJECT / "outputs/num_candidates/distill_4.5B_16seeds"
s16 = pd.read_csv(P16 / "per_video_scores.csv", index_col=0)
s16.columns = s16.columns.astype(int)
s16 = s16[s16.index.str.contains("perspective-center")].dropna()
scen16, true16 = list(s16.index), s16.to_numpy()
grids16 = (np.load(P16 / "first_second_grids_16seeds.npy") * 255).round().astype(np.uint8)


def row(label, choice_, pool, true, exp):
    gain = gains(choice_, pool, true)
    low, high = interval(gain, exp, np.random.default_rng(0))
    pick = true[np.arange(len(true)), sum(s * pool[n] for n, s in choice_).argmax(1)].mean()
    return f"{label:44s} random {true.mean(1).mean():6.2f}  pick {pick:6.2f}  gain {gain.mean():+6.2f} [{low:+6.2f}, {high:+6.2f}]"


lines = [f"Judge chosen on Cosmos3-Super: {fmt}", ""]
p24, t24, e24 = sets["MAGI-1 24B"]
lines += ["MAGI-1 24B, 198 scenarios x 16 candidates (clean test)",
          row("  Cosmos3-Super judge", choice, p24, t24, e24),
          row("  frozen judge (chosen here, in-sample)", FROZEN, p24, t24, e24)]
center = np.array(["perspective-center" in x for x in scen_24b])
pc, tc, ec = {n: v[center] for n, v in p24.items()}, t24[center], e24[center]
lines += ["MAGI-1 24B, center camera only, 66 scenarios x 16 candidates (clean test)",
          row("  Cosmos3-Super judge", choice, pc, tc, ec),
          row("  frozen judge (chosen on all 24B views, in-sample)", FROZEN, pc, tc, ec)]
exp16 = np.array([experiment_of(s) for s in scen16])
for label, idx in (("seeds 0-7 (used to single out Cosmos3-Super)", range(8)), ("seeds 8-15 (clean test)", range(8, 16)),
                   ("all 16 seeds at once", range(16))):
    idx = list(idx)
    pool = signals(grids16[:, idx], past_for(scen16))
    lines += [f"MAGI-1 4.5B, 66 center scenarios, {label}",
              row("  Cosmos3-Super judge", choice, pool, true16[:, idx], exp16),
              row("  frozen judge", FROZEN, pool, true16[:, idx], exp16)]
text = "\n".join(lines) + "\n"
(PROJECT / "outputs/pooled_check/cosmos_super_judge.txt").write_text(text)
print(text)
