"""How many signals? Choose them on non-MAGI-1 videos only, pick the number on non-MAGI-1 videos only, then test on
MAGI-1 24B and 4.5B. A check; the frozen judge is unchanged.

Tuning sets: the 5 non-MAGI-1 sets of analysis/pooled_check.py (Kandinsky-WM, Cosmos3-Nano LB, Cosmos3-Super, Cosmos3-Nano,
SkyReels-V2), whose loading code and greedy recipe this reuses, extended from 3 to up to 11 signals.
Choosing the number of signals K without looking at MAGI-1: leave one non-MAGI-1 set out, choose on the other four,
measure the gain on the one left out, average over the five. The K with the best average is the choice.
Two tuning pools are reported: all five sets (no selection on MAGI-1 at all), and Cosmos3-Super alone (singled out
earlier using 4.5B seeds 0-7, so its seeds 0-7 row is not clean; its K is chosen on halves of its own experiments).
Tests: MAGI-1 24B (all 198, and the 66 center), 4.5B seeds 0-7, seeds 8-15. Gain = pick minus random, 95% CI.

    python archive/explorations/more_signals_non_magi.py
"""
from pathlib import Path

import numpy as np

source = (Path(__file__).resolve().parents[2].joinpath("analysis", "pooled_check.py")).read_text()
exec(source.split("# ---- leave one set out")[0].replace("__file__", repr(str(Path(__file__).resolve().parents[2].joinpath("analysis", "pooled_check.py")))))

others = [k for k in sets if not k.startswith("MAGI-1")]
MAXK = 11


def greedy_path(parts, k_max=MAXK):
    """The greedy order of signals (with signs) on the tuning parts, up to k_max signals."""
    names = list(parts[0][0])
    verdicts, used = [np.zeros(t.shape) for _, t in parts], []
    for _ in range(k_max):
        candidates = [(sum(agreement_sum(v + s * p[n], t) for v, (p, t) in zip(verdicts, parts)), n, s)
                      for n in names for s in (1, -1) if n not in [u for u, _ in used]]
        if not candidates:
            break
        _, n, s = max(candidates)
        verdicts = [v + s * p[n] for v, (p, _) in zip(verdicts, parts)]
        used.append((n, s))
    return used


def mean_gain(choice, pool, true):
    return gains(choice, pool, true).mean()


def pick_k_leave_one_set_out():
    scores = np.zeros(MAXK)
    for held in others:
        path = greedy_path([sets[k][:2] for k in others if k != held])
        p, t, _ = sets[held]
        scores += [mean_gain(path[:k], p, t) for k in range(1, MAXK + 1)]
    return scores / len(others)


def pick_k_halves(name):
    p, t, e = sets[name]
    exps = np.array(sorted(set(e)))
    scores = np.zeros(MAXK)
    for r in range(REPEATS):
        half = set(np.random.default_rng(r).choice(exps, len(exps) // 2, replace=False))
        for tuned_on in (True, False):
            a = np.array([(x in half) == tuned_on for x in e])
            path = greedy_path([({n: v[a] for n, v in p.items()}, t[a])])
            scores += [mean_gain(path[:k], {n: v[~a] for n, v in p.items()}, t[~a]) for k in range(1, MAXK + 1)]
    return scores / (2 * REPEATS)


# MAGI-1 test sets
P16 = PROJECT / "outputs/num_candidates/distill_4.5B_16seeds"
s16 = pd.read_csv(P16 / "per_video_scores.csv", index_col=0)
s16.columns = s16.columns.astype(int)
s16 = s16[s16.index.str.contains("perspective-center")].dropna()
scen16, true16 = list(s16.index), s16.to_numpy()
grids16 = (np.load(P16 / "first_second_grids_16seeds.npy") * 255).round().astype(np.uint8)
exp16 = np.array([experiment_of(s) for s in scen16])
p24, t24, e24 = sets["MAGI-1 24B"]
center = np.array(["perspective-center" in x for x in scen_24b])
tests = {"24B all": (p24, t24, e24),
         "24B center": ({n: v[center] for n, v in p24.items()}, t24[center], e24[center]),
         "4.5B s0-7": (signals(grids16[:, :8], past_for(scen16)), true16[:, :8], exp16),
         "4.5B s8-15": (signals(grids16[:, 8:], past_for(scen16)), true16[:, 8:], exp16)}


def ci(choice, test):
    pool, true, exp = test
    g = gains(choice, pool, true)
    low, high = interval(g, exp, np.random.default_rng(0))
    return f"{g.mean():+.2f} [{low:+.2f},{high:+.2f}]"


fmt = lambda c: ", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in c)      # noqa: E731
lines = []
for label, tuning, k_scores in (("all five non-MAGI-1 sets", others, None), ("Cosmos3-Super alone", ["Cosmos3-Super"], None)):
    k_scores = pick_k_leave_one_set_out() if len(tuning) > 1 else pick_k_halves("Cosmos3-Super")
    best_k = int(np.argmax(k_scores)) + 1
    path = greedy_path([sets[k][:2] for k in tuning])
    lines += [f"Tuned on {label}. Greedy order: {fmt(path)}",
              "  validation gain by K (non-MAGI-1 only): " + " ".join(f"{k}:{v:+.2f}" for k, v in enumerate(k_scores, 1)),
              f"  chosen K = {best_k}", "",
              f"  {'K':>3} " + "".join(f"{name:>22s}" for name in tests)]
    for k in range(1, MAXK + 1):
        mark = "*" if k == best_k else " "
        lines.append(f" {mark}{k:>3} " + "".join(f"{ci(path[:k], test):>22s}" for test in tests.values()))
    lines.append("")
lines += ["Reference, frozen judge (3 signals chosen on 24B): " + "  ".join(f"{n} {ci(FROZEN, t)}" for n, t in tests.items()),
          "* = the K chosen without MAGI-1. The other rows are for reference only: picking K from them would be tuning on MAGI-1."]
text = "\n".join(lines) + "\n"
(PROJECT / "outputs/pooled_check/more_signals_non_magi.txt").write_text(text)
print(text)
