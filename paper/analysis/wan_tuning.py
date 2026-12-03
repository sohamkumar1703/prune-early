"""Choose the judge's 3 signals on Wan 2.2 (16 candidates per scenario) and test on MAGI-1. A check from our
exploration, following the fixed test rule in outputs/wan22/test_rule.txt.
Run link_wan22_candidates.py and evaluate_candidates.py ... --fps 16 first.

    python analysis/wan_tuning.py

Writes outputs/wan22/summary.txt. Needs the public Wan 2.2 candidates in data/ (not in this repository).
"""
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

source = (Path(__file__).with_name("pooled_check.py")).read_text()
exec(source.split("# ---- leave one set out")[0].replace("__file__", repr(str(Path(__file__).with_name("pooled_check.py")))))

OUT = PROJECT / "outputs/wan22"


def wan_set(model):
    scores = pd.read_csv(OUT / model / "per_video_scores.csv", index_col=0)
    scores.columns = scores.columns.astype(int)
    scores = scores.dropna()
    scen = list(scores.index)
    cache = OUT / model / "first_second_grids.npy"
    if cache.exists():
        grids = np.load(cache)
    else:
        paths = [PROJECT / f"data/wan22_videos/{model}/120f/{s}/candidate_{k:03d}.mp4" for s in scen for k in scores.columns]
        fps = int(round(__import__("cv2").VideoCapture(str(paths[0])).get(5)))
        grids = Parallel(n_jobs=6, batch_size=16)(delayed(es.motion_grid)(p, fps) for p in paths)
        grids = (np.stack(grids).reshape(len(scen), len(scores.columns), fps, es.GRID_H, es.GRID_W) * 255).round().astype(np.uint8)
        np.save(cache, grids)
    return (signals(grids, past_for(scen)), scores.to_numpy(), np.array([experiment_of(s) for s in scen]))


wan = {"Wan 2.2 5B": wan_set("wan22_5b"), "Wan 2.2 A14B": wan_set("wan22_a14b")}

P16 = PROJECT / "outputs/num_candidates/distill_4.5B_16seeds"
s16 = pd.read_csv(P16 / "per_video_scores.csv", index_col=0)
s16.columns = s16.columns.astype(int)
s16 = s16[s16.index.str.contains("perspective-center")].dropna()
scen16, true16 = list(s16.index), s16.to_numpy()
grids16 = (np.load(P16 / "first_second_grids_16seeds.npy") * 255).round().astype(np.uint8)
exp16 = np.array([experiment_of(s) for s in scen16])
tests = {"MAGI-1 24B (198)": sets["MAGI-1 24B"],
         "4.5B seeds 0-7": (signals(grids16[:, :8], past_for(scen16)), true16[:, :8], exp16),
         "4.5B seeds 8-15": (signals(grids16[:, 8:], past_for(scen16)), true16[:, 8:], exp16)}


def ci(choice, test):
    pool, true, exp = test
    g = gains(choice, pool, true)
    low, high = interval(g, exp, np.random.default_rng(0))
    return f"{g.mean():+.2f} [{low:+.2f},{high:+.2f}]"


fmt = lambda c: ", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in c)      # noqa: E731
choices = {"A. Wan 2.2 5B": choose([wan["Wan 2.2 5B"][:2]]),
           "B. Wan 2.2 A14B": choose([wan["Wan 2.2 A14B"][:2]]),
           "C. both (main)": choose([wan["Wan 2.2 5B"][:2], wan["Wan 2.2 A14B"][:2]]),
           "frozen judge (24B)": FROZEN}
lines = ["Signals chosen on Wan 2.2 (16 candidates per scenario, scored at 16 fps), tested on MAGI-1.", ""]
for name, (pool, true, exp) in wan.items():
    lines.append(f"{name}: {true.shape[0]} scenarios x {true.shape[1]}, random {true.mean():.2f}, "
                 f"oracle {true.max(1).mean():.2f}, frozen judge on it {ci(FROZEN, (pool, true, exp))}")
lines += ["", f"{'chosen on':22s}" + "".join(f"{t:>24s}" for t in tests) + "   signals"]
for name, c in choices.items():
    lines.append(f"{name:22s}" + "".join(f"{ci(c, t):>24s}" for t in tests.values()) + f"   {fmt(c)}")
text = "\n".join(lines) + "\n"
(OUT / "summary.txt").write_text(text)
print(text)
