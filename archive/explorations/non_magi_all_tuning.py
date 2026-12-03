"""Step 19: choose the judge's signals on Wan 2.2 (5B, A14B) and the five other non-MAGI sets only, no MAGI-1 videos,
then test on MAGI-1 24B (all 198 views) and 4.5B (seeds 0-7 and 8-15). Each set counts equally.
The option to report is picked by leave-one-set-out over the seven non-MAGI sets (no MAGI-1 data used to pick).

    python archive/explorations/non_magi_all_tuning.py

Writes outputs/step19/summary.txt and options.csv.
"""
from pathlib import Path

import numpy as np

src = Path(__file__).resolve().parents[2].joinpath("analysis", "best_judge.py").read_text()
head = src.split("experiments = np.array")[0].replace("__file__", repr(str(Path(__file__).resolve().parents[2].joinpath("analysis", "best_judge.py"))))
exec(head)
tail = src.split("P16 = PROJECT")[1].split("frozen_cv = ")[0]
exec("P16 = PROJECT" + tail)

OUT = PROJECT / "outputs/step19"
assert len(other) == 7, list(other)


def parts_of(names):
    return [(other[n][0], other[n][1], 1.0 / len(other[n][1])) for n in names]


def held_out_non_magi(kind, param):
    g = []
    for left in other:
        beta, _ = fit(kind, param, parts_of([n for n in other if n != left]))
        g.append(judge_gain(beta, other[left]).mean())
    return np.mean(g), g


rows = []
for label, kind, param, extra in options:
    if extra != 0.0:
        continue
    label = label.replace(", others x0", "")
    loso, per_set = held_out_non_magi(kind, param)
    beta, used = fit(kind, param, parts_of(list(other)))
    res = {name: judge_gain(beta, data) for name, data in tests.items()}
    rows.append(dict(option=label, kind=kind, param=param, loso_non_magi=loso,
                     signals=", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in used) if used else "all 11 weighted",
                     **{name: ci(beta, data) for name, data in tests.items()}))
    print(f"{label:28s} loso {loso:+.2f}  " + "  ".join(ci(beta, d) for d in tests.values()), flush=True)

table = pd.DataFrame(rows)
table.to_csv(OUT / "options.csv", index=False)
best = table.loc[table.loso_non_magi.idxmax()]
names = list(tests)
lines = ["Step 19: signals chosen on non-MAGI videos only (" + ", ".join(other) + "), each set weighted equally.",
         "Pick = best leave-one-set-out gain over the seven non-MAGI sets. MAGI-1 is test only here.", "",
         f"{'option':24s} {'non-MAGI LOSO':>13s} " + " ".join(f"{n.split(' (')[0]:>24s}" for n in names)]
for _, r in table.iterrows():
    mark = " <- picked" if r.option == best.option else ""
    lines.append(f"{r.option:24s} {r.loso_non_magi:+13.2f} " + " ".join(f"{r[n]:>24s}" for n in names) + mark)
lines.append(f"{'frozen judge (24B)':24s} {'':>13s} " + " ".join(f"{ci(frozen_beta, tests[n]):>24s}" for n in names))
lines += ["", f"Picked: {best.option}   signals: {best.signals}",
          "Note: the 24B column is a clean test here (24B was not used), unlike for the frozen judge."]
text = "\n".join(lines) + "\n"
(OUT / "summary.txt").write_text(text)
print(text)
