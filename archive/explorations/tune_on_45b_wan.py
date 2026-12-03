"""Step 21b: the judges chosen on MAGI-1 4.5B (step 21) tested on Wan 2.2 5B and A14B (16 candidates, 16 fps).
Refits greedy 2 and greedy 6 on 4.5B (both groupings) and compares with the frozen judge. Wan was not used to choose.

    python archive/explorations/tune_on_45b_wan.py
"""
from pathlib import Path

src = Path(__file__).resolve().parents[2].joinpath("analysis", "tune_on_45b.py").read_text()
exec(src.split("options = [(f")[0].replace("__file__", repr(str(Path(__file__).resolve().parents[2].joinpath("analysis", "tune_on_45b.py")))))

wan = {k: other[k] for k in ("Wan 2.2 5B", "Wan 2.2 A14B")}
groupings = {"16 together": [tune[next(iter(tune))]], "two sets of 8": halves8}
lines = ["Step 21b: judges chosen on MAGI-1 4.5B center, tested on Wan 2.2 (Wan not used to choose).", "",
         f"{'judge':34s} " + " ".join(f"{n:>24s}" for n in wan) + "   signals"]
for gname, parts in groupings.items():
    for k in (2, 6):
        beta, used = fit_greedy([(p[0], p[1], 1.0) for p in parts], k)
        lines.append(f"{f'greedy {k}, {gname}':34s} " + " ".join(f"{ci(beta, d):>24s}" for d in wan.values())
                     + "   " + ", ".join(f"{'+' if s > 0 else '-'}{n}" for n, s in used))
lines.append(f"{'frozen judge (24B)':34s} " + " ".join(f"{ci(frozen_beta, d):>24s}" for d in wan.values()))
text = "\n".join(lines) + "\n"
(OUT / "summary_wan.txt").write_text(text)
print(text)
