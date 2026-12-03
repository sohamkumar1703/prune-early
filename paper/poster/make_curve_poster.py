"""Poster slide 7, left chart: best-of-M with every candidate finished, picked by GeoPhys++ or by our judge.
The pruning line of the report's Figure 1 is left out here, the right chart covers keeping the top K at 1 s.
Reuses analysis/compare_main.py's numbers (its outputs are rewritten unchanged), only the plot differs.

    python poster/make_curve_poster.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPT = ROOT / "analysis/compare_main.py"
sys.argv = [str(SCRIPT), str(ROOT / "outputs/magi_4.5B/distill_4.5B_main")]
exec(SCRIPT.read_text().split("plt.rcParams.update")[0].replace("__file__", repr(str(SCRIPT))))

plt.rcParams.update({"font.size": 10.5})       # larger than the report's curve.png, read on a printed poster
fig, axis = plt.subplots(figsize=(3.4, 2.5))
axis.plot(range(1, c + 1), [full[m].mean() for m in range(1, c + 1)], "-s", ms=4, color="gray", label="Best-of-M (GeoPhys++)")
ours = [float(v.split()[1]) for v in (folder / "judge_baseline.txt").read_text().split("\n")[0].split(": ")[1].split(", ")]
axis.plot(range(1, c + 1), ours, "--^", ms=4, color="tab:orange", label="Best-of-M (our judge)")
for m in range(1, c + 1):
    print(f"M={m}  GeoPhys++ {full[m].mean():.2f}  our judge {ours[m - 1]:.2f}")
axis.axhline(oracle.mean(), color="gray", ls=":", label="Oracle")
axis.set_xlim(0.65, 8.35)
axis.set_xticks(range(1, 9))
axis.set_xlabel("GPU compute (full videos)")
axis.set_ylabel("Physics-IQ of the pick")
axis.spines[["top", "right"]].set_visible(False)
axis.legend(frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(0, 0.9))
fig.tight_layout()
fig.savefig(HERE / "curve_poster.png", dpi=300)
print("wrote", HERE / "curve_poster.png")
